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
from .pager import PackedSlabStore, PageStore, fresh_state


def _repeat_tile_dim(tensor: torch.Tensor, old_bank: int, waves: int, factor: int, tile_dim: int) -> torch.Tensor:
    """Duplicate each tile entry `factor` times within its disjoint wave bank along `tile_dim`."""
    chunks = []
    for w in range(waves):
        sl = tensor.narrow(tile_dim, w * old_bank, old_bank)
        rep = torch.repeat_interleave(sl, repeats=factor, dim=tile_dim)
        chunks.append(rep)
    return torch.cat(chunks, dim=tile_dim)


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
            for c in range(factor):
                dst_idx = w * (old_bank * factor) + i * factor + c
                w_copy = {k: v.clone() for k, v in tile_rec["weights"].items()}
                if c > 0 and "w_down.weight" in w_copy:
                    w_copy["w_down.weight"] = w_copy["w_down.weight"] + torch.randn(
                        w_copy["w_down.weight"].shape, generator=g, dtype=w_copy["w_down.weight"].dtype
                    ) * jitter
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
