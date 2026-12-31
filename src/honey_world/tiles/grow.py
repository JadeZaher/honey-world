"""Progressive tile growth (neurogenesis / tile splitting) for the tiled core.

Duplicates each trained tile within its disjoint wave bank into `factor` daughter tiles with tiny
symmetry-breaking jitter on `w_down` and `Core.router`, preserving function at step 0 while
multiplying parameter capacity without cold-tile starvation. Also splits `router_bias` and fast-weight fields.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from .model import TilesConfig
from .pager import PackedSlabStore, PageStore, dequantize_tile_weights, fresh_state, quantize_tile_weights


def _repeat_tile_dim(tensor: torch.Tensor, old_bank: int, waves: int, factor: int, tile_dim: int) -> torch.Tensor:
    """Duplicate each tile entry `factor` times within its disjoint wave bank along `tile_dim`."""
    chunks = []
    for w in range(waves):
        sl = tensor.narrow(tile_dim, w * old_bank, old_bank)
        rep = torch.repeat_interleave(sl, repeats=factor, dim=tile_dim)
        chunks.append(rep)
    return torch.cat(chunks, dim=tile_dim)


def _fit_dense_to_product_key(target_w: torch.Tensor, pk_dim: int, jitter: float, g: torch.Generator) -> dict[str, torch.Tensor]:
    """Factorize dense router rows [N, D] into additive Product-Key projections `(K1 @ Q1) + (K2 @ Q2)` via rank-2 SVD."""
    n_tiles, d_model = target_w.shape
    side = int(math.ceil(math.sqrt(n_tiles)))
    pad = side * side - n_tiles
    if pad > 0:
        w_full = torch.cat([target_w, target_w[-1:].expand(pad, d_model)], dim=0)
    else:
        w_full = target_w
    grid = w_full.float().view(side, side, d_model)
    w1 = grid.mean(dim=1)                        # [side, d]
    w2 = (grid - w1.unsqueeze(1)).mean(dim=0)    # [side, d]

    def _factor(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        r = min(u.size(1), pk_dim)
        k_mat = torch.zeros(side, pk_dim, dtype=target_w.dtype)
        q_mat = torch.zeros(pk_dim, d_model, dtype=target_w.dtype)
        sr = s[:r].clamp(min=0.0).sqrt()
        k_mat[:, :r] = (u[:, :r] * sr.unsqueeze(0)).to(target_w.dtype)
        q_mat[:r, :] = (sr.unsqueeze(1) * vh[:r, :]).to(target_w.dtype)
        if jitter > 0.0:
            k_mat = k_mat + torch.randn(k_mat.shape, generator=g, dtype=target_w.dtype) * jitter
            q_mat = q_mat + torch.randn(q_mat.shape, generator=g, dtype=target_w.dtype) * jitter
        return q_mat, k_mat

    q1, k1 = _factor(w1)
    q2, k2 = _factor(w2)
    return {"pk_q1.weight": q1, "pk_k1.weight": k1, "pk_q2.weight": q2, "pk_k2.weight": k2}


def split_checkpoint(src_pages: Path, dst_pages: Path, factor: int = 2, jitter: float = 1e-3, seed: int = 7,
                     cfg_overrides: dict | None = None) -> TilesConfig:
    """Split a saved `src_pages` checkpoint by `factor` per wave bank into `dst_pages`."""
    if factor < 2:
        raise ValueError("factor must be >= 2")
    rec = torch.load(src_pages / "core.pt", map_location="cpu", weights_only=True)
    old_cfg = TilesConfig(**{k: rec["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in rec["cfg"]})
    new_n = old_cfg.n_tiles * factor
    overrides = dict(cfg_overrides or {})
    overrides.pop("n_tiles", None)
    new_cfg = TilesConfig(**{**vars(old_cfg), **overrides, "n_tiles": new_n})

    g = torch.Generator().manual_seed(seed)
    core_sd = {k: v.clone() for k, v in rec["core"].items()}
    old_bank = old_cfg.n_tiles // old_cfg.waves
    if old_cfg.product_key_routing and "pk_k1.weight" in core_sd and "pk_k2.weight" in core_sd:
        new_side = int(math.ceil(math.sqrt(new_n)))
        for k_name in ("pk_k1.weight", "pk_k2.weight"):
            old_k = core_sd[k_name]
            reps = (new_side + old_k.size(0) - 1) // old_k.size(0)
            grown = old_k.repeat_interleave(reps, dim=0)[:new_side].clone()
            if grown.size(0) > old_k.size(0):
                noise = torch.randn(grown.shape, generator=g, dtype=grown.dtype) * jitter
                noise[::reps] = 0.0
                grown = grown + noise
            core_sd[k_name] = grown
        core_sd.pop("router.weight", None)
    elif (not old_cfg.product_key_routing) and new_cfg.product_key_routing and "router.weight" in core_sd:
        old_router = core_sd["router.weight"]
        new_rows = []
        for w in range(old_cfg.waves):
            for i in range(old_bank):
                row = old_router[w * old_bank + i]
                for c in range(factor):
                    noise = torch.randn(row.shape, generator=g, dtype=row.dtype) * (jitter if c > 0 else 0.0)
                    new_rows.append(row + noise)
        target_w = torch.stack(new_rows, dim=0)
        core_sd.update(_fit_dense_to_product_key(target_w, new_cfg.pk_dim, jitter, g))
        core_sd.pop("router.weight", None)
    elif "router.weight" in core_sd:
        old_router = core_sd["router.weight"]
        new_rows = []
        for w in range(old_cfg.waves):
            for i in range(old_bank):
                row = old_router[w * old_bank + i]
                for c in range(factor):
                    noise = torch.randn(row.shape, generator=g, dtype=row.dtype) * (jitter if c > 0 else 0.0)
                    new_rows.append(row + noise)
        core_sd["router.weight"] = torch.stack(new_rows, dim=0)
    if "router_bias" in core_sd and core_sd["router_bias"].numel() == old_cfg.n_tiles:
        core_sd["router_bias"] = _repeat_tile_dim(core_sd["router_bias"], old_bank, old_cfg.waves, factor, tile_dim=0)
    elif new_cfg.aux_free_balance and ("router_bias" not in core_sd or core_sd["router_bias"].numel() != new_n):
        core_sd["router_bias"] = torch.zeros(new_n)

    dst_pages.mkdir(parents=True, exist_ok=True)
    use_slab = (src_pages / "tiles.slab").exists()
    src_store = PackedSlabStore(src_pages) if use_slab else PageStore(src_pages)
    dst_store = PackedSlabStore(dst_pages) if use_slab else PageStore(dst_pages)
    for w in range(old_cfg.waves):
        for i in range(old_bank):
            src_idx = w * old_bank + i
            if not src_store.has(src_idx):
                continue
            tile_rec = src_store.load(src_idx, device=torch.device("cpu"))
            base_w = dequantize_tile_weights(tile_rec["weights"])
            for c in range(factor):
                dst_idx = w * (old_bank * factor) + i * factor + c
                w_copy = {k: v.clone() for k, v in base_w.items()}
                if c > 0 and "w_down.weight" in w_copy:
                    w_copy["w_down.weight"] = w_copy["w_down.weight"] + torch.randn(
                        w_copy["w_down.weight"].shape, generator=g, dtype=w_copy["w_down.weight"].dtype
                    ) * jitter
                if new_cfg.slab_bits in (4, 8):
                    w_copy = quantize_tile_weights(w_copy, bits=new_cfg.slab_bits)
                dst_store.save(dst_idx, {"weights": w_copy, "adam": fresh_state(new_cfg.attn_out_proj, new_cfg.diff_attn, new_cfg.wave_velocity), "seed": 1000 + dst_idx})
    dst_store.flush()

    new_adam = fresh_state()
    new_adam["names"] = rec["adam"]["names"]
    payload: dict = {"core": core_sd, "adam": new_adam, "cfg": vars(new_cfg)}
    if "pheromone" in rec:
        pr = rec["pheromone"]
        payload["pheromone"] = {
            "cfg": pr["cfg"],
            "field": _repeat_tile_dim(pr["field"], old_bank, old_cfg.waves, factor, tile_dim=1),
            "neg_field": _repeat_tile_dim(pr["neg_field"], old_bank, old_cfg.waves, factor, tile_dim=1),
        }
    if "delta_pheromone" in rec:
        dr = rec["delta_pheromone"]
        dp_out = {
            "cfg": dr["cfg"],
            "S": _repeat_tile_dim(dr["S"], old_bank, old_cfg.waves, factor, tile_dim=1),
        }
        if "regions" in dr:
            dp_out["regions"] = _repeat_tile_dim(dr["regions"], old_bank, old_cfg.waves, factor, tile_dim=2)
        if "active_flower" in dr:
            dp_out["active_flower"] = dr["active_flower"].clone()
        payload["delta_pheromone"] = dp_out
    for opt_key in ("patcher", "deliberation", "hierarchy_opt", "episodic"):
        if opt_key in rec:
            payload[opt_key] = rec[opt_key]
    torch.save(payload, dst_pages / "core.pt")
    return new_cfg


def repack_slab_quantized(src_pages: Path, dst_pages: Path, slab_bits: int = 4) -> dict:
    """Repack a saved checkpoint's tiles into an inference-only quantized slab (zero optimizer bloat)."""
    if slab_bits not in (4, 8):
        raise ValueError("slab_bits must be 4 or 8")
    rec = torch.load(src_pages / "core.pt", map_location="cpu", weights_only=True)
    cfg = TilesConfig(**{k: rec["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in rec["cfg"]})
    cfg_dict = {**vars(cfg), "slab_bits": slab_bits}

    dst_pages.mkdir(parents=True, exist_ok=True)
    src_store = PackedSlabStore(src_pages) if (src_pages / "tiles.slab").exists() else PageStore(src_pages)
    dst_store = PackedSlabStore(dst_pages)
    packed_count = 0
    for idx in range(cfg.n_tiles):
        if not src_store.has(idx):
            continue
        tile_rec = src_store.load(idx, device=torch.device("cpu"))
        w_f = dequantize_tile_weights(tile_rec["weights"])
        w_q = quantize_tile_weights(w_f, bits=slab_bits)
        dst_store.save(idx, {"weights": w_q, "adam": fresh_state(cfg.attn_out_proj, cfg.diff_attn, cfg.wave_velocity), "seed": tile_rec.get("seed", 1000 + idx)})
        packed_count += 1
    dst_store.flush()
    payload = {k: v for k, v in rec.items() if k != "cfg"}
    payload["cfg"] = cfg_dict
    torch.save(payload, dst_pages / "core.pt")
    slab_bytes = (dst_pages / "tiles.slab").stat().st_size if (dst_pages / "tiles.slab").exists() else 0
    return {"tiles_repacked": packed_count, "slab_bits": slab_bits, "slab_bytes": slab_bytes}
