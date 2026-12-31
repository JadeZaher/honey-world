"""Specialist Tile Packs: spawn, mount, freeze-base train, save, and unmount modular domain-expert slabs.

Each specialist pack is a self-contained portable directory (`manifest.json`, `router.pt`, `tiles.slab`,
`tiles.idx.json`) that can be mounted onto any matching `d_model` base checkpoint (dense or Product-Key),
trained in isolation with `freeze_base=True` (zero base forgetting, zero base tile writes), and swapped at will.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from .model import Core, Tile, TilesConfig
from .pager import PackedSlabStore, PageStore, adam_step, cpu_adam, cpu_state, dequantize_tile_weights, fresh_state

if TYPE_CHECKING:
    from .step import TiledModel


@dataclass(frozen=True)
class SpecialistManifest:
    name: str
    n_specialist_tiles: int
    waves: int
    d_model: int
    ffn_mult: int
    n_heads: int
    base_n_tiles: int
    created_at: str


def _wave_index_maps(base_n: int, spec_n: int, waves: int) -> tuple[dict[int, int], dict[int, int], list[int], list[int]]:
    """Map mounted global tile IDs <-> base IDs / specialist pack IDs (`0..spec_n-1`) across `waves` banks."""
    b_bank = base_n // waves
    s_bank = spec_n // waves
    new_bank = b_bank + s_bank
    glob_to_base: dict[int, int] = {}
    glob_to_spec: dict[int, int] = {}
    base_globs: list[int] = []
    spec_globs: list[int] = []
    for w in range(waves):
        for i in range(b_bank):
            g = w * new_bank + i
            glob_to_base[g] = w * b_bank + i
            base_globs.append(g)
        for j in range(s_bank):
            g = w * new_bank + b_bank + j
            glob_to_spec[g] = w * s_bank + j
            spec_globs.append(g)
    return glob_to_base, glob_to_spec, base_globs, spec_globs


class OverlayPageStore(PageStore):
    """Routes base tile IDs to `base_store` and mounted specialist tile IDs to `spec_store` (`tiles.slab`)."""

    def __init__(self, root: Path, base_store: PageStore | None, spec_store: PackedSlabStore,
                 glob_to_base: dict[int, int], glob_to_spec: dict[int, int],
                 base_cfg: TilesConfig, freeze_base: bool = False) -> None:
        super().__init__(root)
        self.base_store = base_store
        self.spec_store = spec_store
        self.glob_to_base = glob_to_base
        self.glob_to_spec = glob_to_spec
        self.base_cfg = base_cfg
        self.freeze_base = freeze_base

    def has(self, index: int) -> bool:
        if index in self.glob_to_spec:
            return self.spec_store.has(self.glob_to_spec[index])
        return index in self.glob_to_base

    def load(self, index: int, device: torch.device | None = None) -> dict:
        if index in self.glob_to_spec:
            rec = self.spec_store.load(self.glob_to_spec[index], device)
            self.reads += 1
            return rec
        b_idx = self.glob_to_base[index]
        if self.base_store is not None and self.base_store.has(b_idx):
            rec = self.base_store.load(b_idx, device)
            self.reads += 1
            return rec
        dev = device or torch.device("cpu")
        fresh_tile = Tile(self.base_cfg, seed=1000 + b_idx, tile_index=b_idx).to(dev)
        return {"weights": dict(fresh_tile.state_dict()), "adam": fresh_state(self.base_cfg.attn_out_proj, self.base_cfg.diff_attn, self.base_cfg.wave_velocity), "seed": 1000 + b_idx}

    def save(self, index: int, record: dict) -> None:
        if index in self.glob_to_spec:
            self.spec_store.save(self.glob_to_spec[index], record)
            self.writes += 1
        elif not self.freeze_base and self.base_store is not None and index in self.glob_to_base:
            self.base_store.save(self.glob_to_base[index], record)
            self.writes += 1

    def flush(self) -> None:
        self.spec_store.flush()
        if not self.freeze_base and self.base_store is not None:
            self.base_store.flush()


def spawn_specialist_pack(
    base_pages: Path,
    pack_path: Path,
    name: str = "specialist",
    n_specialist_tiles: int = 8,
    jitter: float = 1e-3,
    seed: int = 7,
) -> SpecialistManifest:
    """Clone warm parent tiles + router keys from `base_pages` into a portable `pack_path` specialist slab."""
    rec = torch.load(base_pages / "core.pt", map_location="cpu", weights_only=True)
    cfg = TilesConfig(**{k: rec["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in rec["cfg"]})
    if n_specialist_tiles <= 0 or n_specialist_tiles % cfg.waves != 0:
        raise ValueError(f"n_specialist_tiles ({n_specialist_tiles}) must be positive and divisible by waves ({cfg.waves})")
    pack_path.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    base_core = Core(cfg)
    base_core.load_state_dict(rec["core"], strict=False)
    base_store = PackedSlabStore(base_pages) if (base_pages / "tiles.slab").exists() else PageStore(base_pages)
    spec_store = PackedSlabStore(pack_path)

    b_bank = cfg.n_tiles // cfg.waves
    s_bank = n_specialist_tiles // cfg.waves
    bias_all = base_core.router_bias if base_core.router_bias is not None else torch.zeros(cfg.n_tiles)
    parent_ids: list[int] = []
    for w in range(cfg.waves):
        scores = bias_all[w * b_bank : (w + 1) * b_bank]
        order = torch.argsort(scores, descending=True).tolist()
        for j in range(s_bank):
            p_idx = w * b_bank + order[j % len(order)]
            parent_ids.append(p_idx)
            s_idx = w * s_bank + j
            if base_store.has(p_idx):
                w_copy = {k: v.clone() for k, v in dequantize_tile_weights(base_store.load(p_idx)["weights"]).items()}
            else:
                w_copy = cpu_state(Tile(cfg, seed=1000 + p_idx, tile_index=p_idx).state_dict())
            if "w_down.weight" in w_copy:
                w_copy["w_down.weight"] = w_copy["w_down.weight"] + torch.randn(
                    w_copy["w_down.weight"].shape, generator=g, dtype=w_copy["w_down.weight"].dtype
                ) * jitter
            spec_store.save(s_idx, {"weights": w_copy, "adam": fresh_state(cfg.attn_out_proj, cfg.diff_attn, cfg.wave_velocity), "seed": 50000 + s_idx})
    spec_store.flush()

    with torch.no_grad():
        if not cfg.product_key_routing and base_core.router is not None:
            r_rows = base_core.router.weight[parent_ids].clone()
        else:
            # Least-squares warm-start projection matching parent Product-Key scores
            probes = torch.randn(max(256, cfg.d_model * 2), cfg.d_model, generator=g)
            targets = base_core.raw_router_logits(probes)[:, parent_ids]
            sol = torch.linalg.lstsq(probes, targets).solution  # [D, K_spec]
            r_rows = sol.T.contiguous()
        r_rows.mul_(1.05).add_(torch.randn(r_rows.shape, generator=g, dtype=r_rows.dtype) * jitter)
        r_bias = bias_all[parent_ids].clone()

    router_adam = fresh_state()
    router_adam["names"] = ["spec_proj"]
    torch.save({"router_rows": r_rows, "router_bias": r_bias, "adam": router_adam}, pack_path / "router.pt")
    manifest = SpecialistManifest(
        name=name, n_specialist_tiles=n_specialist_tiles, waves=cfg.waves,
        d_model=cfg.d_model, ffn_mult=cfg.ffn_mult, n_heads=cfg.n_heads,
        base_n_tiles=cfg.n_tiles, created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (pack_path / "manifest.json").write_text(json.dumps(vars(manifest), indent=2), encoding="utf-8")
    return manifest


def mount_specialist_pack(model: TiledModel, pack_path: Path, freeze_base: bool = True) -> list[int]:
    """Mount `pack_path` onto `model` in-place; returns mounted global specialist tile IDs."""
    if getattr(model, "_mounted_pack", None) is not None:
        raise RuntimeError("A specialist pack is already mounted; unmount it before mounting another.")
    m_raw = json.loads((pack_path / "manifest.json").read_text(encoding="utf-8"))
    manifest = SpecialistManifest(**{k: m_raw[k] for k in SpecialistManifest.__dataclass_fields__})
    if manifest.d_model != model.cfg.d_model or manifest.waves != model.cfg.waves:
        raise ValueError(f"Pack (d={manifest.d_model}, waves={manifest.waves}) mismatches model (d={model.cfg.d_model}, waves={model.cfg.waves})")

    model.close()
    if model.cache.store is not None:
        model.cache.store.flush()

    base_n = model.cfg.n_tiles
    spec_n = manifest.n_specialist_tiles
    waves = model.cfg.waves
    g2b, g2s, base_globs, spec_globs = _wave_index_maps(base_n, spec_n, waves)
    dev = model.core.emb.weight.device
    r_rec = torch.load(pack_path / "router.pt", map_location="cpu", weights_only=True)

    new_cfg = TilesConfig(**{**vars(model.cfg), "n_tiles": base_n + spec_n})
    spec_proj = nn.Linear(new_cfg.d_model, spec_n, bias=False).to(dev)
    with torch.no_grad():
        spec_proj.weight.copy_(r_rec["router_rows"].to(dev))

    saved_bias = model.core.router_bias.detach().clone() if model.core.router_bias is not None else None
    if model.core.router_bias is not None:
        b_bank, s_bank = base_n // waves, spec_n // waves
        s_bias = r_rec["router_bias"].to(dev)
        parts = []
        for w in range(waves):
            parts.append(model.core.router_bias[w * b_bank : (w + 1) * b_bank])
            parts.append(s_bias[w * s_bank : (w + 1) * s_bank])
        model.core.router_bias = torch.cat(parts, dim=0)

    model.cfg = new_cfg
    model.core.cfg = new_cfg
    model.cache.cfg = new_cfg
    model.core.base_n_tiles = base_n
    model.core.spec_proj = spec_proj
    model.core.freeze_base_router = freeze_base

    spec_store = PackedSlabStore(pack_path)
    base_store = model.cache.store
    base_cfg_orig = TilesConfig(**{**vars(new_cfg), "n_tiles": base_n})
    model.cache.store = OverlayPageStore(pack_path, base_store, spec_store, g2b, g2s, base_cfg_orig, freeze_base=freeze_base)

    # Expand transient fast-weight fields along tile axis if enabled
    b_bank, s_bank = base_n // waves, spec_n // waves
    if model.pheromone is not None:
        model.pheromone.n_tiles = new_cfg.n_tiles
        for attr in ("field", "neg_field"):
            old_f = getattr(model.pheromone, attr).detach()
            chunks = []
            for w in range(waves):
                chunks.append(old_f[:, w * b_bank : (w + 1) * b_bank])
                chunks.append(torch.zeros(old_f.size(0), s_bank, old_f.size(2), device=old_f.device, dtype=old_f.dtype))
            setattr(model.pheromone, attr, torch.cat(chunks, dim=1))
    if model.delta_pheromone is not None:
        dp = model.delta_pheromone
        dp.n_tiles = new_cfg.n_tiles
        r = dp.cfg.rank
        s_chunks, reg_chunks = [], []
        for w in range(waves):
            s_chunks.append(dp.S.detach()[:, w * b_bank : (w + 1) * b_bank])
            s_chunks.append(torch.zeros(dp.S.size(0), s_bank, r, r, device=dp.S.device, dtype=dp.S.dtype))
            reg_chunks.append(dp.regions.detach()[:, :, w * b_bank : (w + 1) * b_bank])
            reg_chunks.append(torch.zeros(dp.regions.size(0), dp.n_regions, s_bank, r, r, device=dp.regions.device, dtype=dp.regions.dtype))
        dp.S = torch.cat(s_chunks, dim=1)
        dp.regions = torch.cat(reg_chunks, dim=2)

    spec_adam = dict(r_rec.get("adam", fresh_state()))
    spec_adam["names"] = ["spec_proj"]
    if "spec_proj" in spec_adam:
        m_t, v_t = spec_adam["spec_proj"]
        spec_adam["spec_proj"] = (
            (m_t[0].to(dev), m_t[1].to(dev) if isinstance(m_t[1], torch.Tensor) else m_t[1]) if isinstance(m_t, tuple) else m_t.to(dev),
            (v_t[0].to(dev), v_t[1].to(dev) if isinstance(v_t[1], torch.Tensor) else v_t[1]) if isinstance(v_t, tuple) else v_t.to(dev),
        )

    prev_core_scale = model.core_lr_scale
    if freeze_base:
        model.frozen_tiles = set(base_globs)
        model.core_lr_scale = 0.0
        base_idx_t = torch.tensor(base_globs, dtype=torch.long, device=dev)
        spec_idx_t = torch.tensor(spec_globs, dtype=torch.long, device=dev)

        def _hook(m: TiledModel, c_grads: list[torch.Tensor]) -> None:
            assert m.core.spec_proj is not None
            adam_step([m.core.spec_proj.weight], [c_grads[1]], spec_adam, m.lr, m.weight_decay,
                      quantized=m.quantized_adam, max_grad_norm=m.grad_clip)
            if m.core.router_bias is not None and saved_bias is not None:
                m.core.router_bias[base_idx_t] = saved_bias.to(m.core.router_bias.device)
                rb_dev = m.core.router_bias.device
                idx_s = spec_idx_t.to(rb_dev)
                for w in range(waves):
                    sl = idx_s[w * s_bank : (w + 1) * s_bank]
                    sb = m.core.router_bias[sl]
                    b_mean = saved_bias[w * b_bank : (w + 1) * b_bank].to(rb_dev).mean()
                    m.core.router_bias[sl] = ((sb - sb.mean()) + b_mean).clamp(b_mean - 0.15, b_mean + 0.15)

        model.specialist_step_hook = _hook
    else:
        r_names = [n for n, _ in model.core.router_parameters()]
        model.core_adam["names"] = ["emb", *r_names, "norm"] + [
            n for n in model.core_adam["names"] if n not in ("emb", "router", "pk_q1", "pk_q2", "pk_k1", "pk_k2", "spec_proj", "norm")
        ]

    model._mounted_pack = {
        "path": pack_path, "base_n": base_n, "spec_n": spec_n, "base_store": base_store,
        "spec_store": spec_store, "base_globs": base_globs, "spec_globs": spec_globs,
        "saved_bias": saved_bias, "spec_adam": spec_adam, "prev_core_scale": prev_core_scale,
    }
    return spec_globs


def save_specialist_pack(model: TiledModel, pack_path: Path | None = None) -> Path:
    """Flush dirty specialist tiles and save updated specialist router rows/biases into `pack_path`."""
    state = getattr(model, "_mounted_pack", None)
    if state is None or model.core.spec_proj is None:
        raise RuntimeError("No specialist pack is mounted on `model`.")
    dst = pack_path or state["path"]
    for idx in list(model.cache.tiles):
        if idx in state["spec_globs"]:
            model.cache.evict(idx)
    state["spec_store"].flush()
    spec_bias = (
        model.core.router_bias[state["spec_globs"]].detach().cpu()
        if model.core.router_bias is not None
        else torch.zeros(state["spec_n"])
    )
    torch.save({
        "router_rows": model.core.spec_proj.weight.detach().cpu(),
        "router_bias": spec_bias,
        "adam": cpu_adam(state["spec_adam"]),
    }, dst / "router.pt")
    return dst


def unmount_specialist_pack(model: TiledModel, save: bool = True) -> None:
    """Flush (optional) and detach the mounted specialist pack, restoring the base model state cleanly."""
    state = getattr(model, "_mounted_pack", None)
    if state is None:
        return
    if save:
        save_specialist_pack(model)
    model.close()
    base_n = state["base_n"]
    orig_cfg = TilesConfig(**{**vars(model.cfg), "n_tiles": base_n})
    model.cfg = orig_cfg
    model.core.cfg = orig_cfg
    model.cache.cfg = orig_cfg
    model.core.spec_proj = None
    model.core.freeze_base_router = False
    if state["saved_bias"] is not None:
        model.core.router_bias = state["saved_bias"].to(model.core.emb.weight.device)
    model.cache.store = state["base_store"]
    model.frozen_tiles.clear()
    model.specialist_step_hook = None
    model.core_lr_scale = state["prev_core_scale"]
    if model.pheromone is not None:
        model.pheromone.n_tiles = base_n
        model.pheromone.field = model.pheromone.field[:, state["base_globs"]].detach()
        model.pheromone.neg_field = model.pheromone.neg_field[:, state["base_globs"]].detach()
    if model.delta_pheromone is not None:
        model.delta_pheromone.n_tiles = base_n
        model.delta_pheromone.S = model.delta_pheromone.S[:, state["base_globs"]].detach()
        model.delta_pheromone.regions = model.delta_pheromone.regions[:, :, state["base_globs"]].detach()
    r_names = [n for n, _ in model.core.router_parameters()]
    model.core_adam["names"] = ["emb", *r_names, "norm"] + [
        n for n in model.core_adam["names"] if n not in ("emb", "router", "pk_q1", "pk_q2", "pk_k1", "pk_k2", "spec_proj", "norm")
    ]
    model._mounted_pack = None


def main() -> None:
    p = argparse.ArgumentParser(description="Spawn or inspect modular Specialist Tile Packs.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("spawn", help="Spawn a warm-started specialist pack from a base checkpoint.")
    sp.add_argument("--base", type=Path, required=True, help="Base checkpoint `pages/` directory.")
    sp.add_argument("--pack", type=Path, required=True, help="Destination specialist pack directory.")
    sp.add_argument("--name", default="specialist", help="Domain/specialist pack name.")
    sp.add_argument("--tiles", type=int, default=8, help="Number of specialist tiles (divisible by waves).")
    sp.add_argument("--jitter", type=float, default=1e-3)
    sp.add_argument("--seed", type=int, default=7)
    inf = sub.add_parser("info", help="Print manifest and slab stats of a specialist pack.")
    inf.add_argument("--pack", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "spawn":
        m = spawn_specialist_pack(args.base, args.pack, name=args.name, n_specialist_tiles=args.tiles, jitter=args.jitter, seed=args.seed)
        print(json.dumps(vars(m), indent=2))
    elif args.cmd == "info":
        m = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
        slab_kb = round((args.pack / "tiles.slab").stat().st_size / 1024.0, 1) if (args.pack / "tiles.slab").exists() else 0.0
        print(json.dumps({**m, "slab_kib": slab_kb}, indent=2))


if __name__ == "__main__":
    main()
