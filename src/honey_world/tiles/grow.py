"""Progressive tile growth (neurogenesis / tile splitting) for the tiled core.

Duplicates each trained tile within its disjoint wave bank into `factor` daughter tiles with tiny
symmetry-breaking jitter on `w_down` and `Core.router`, preserving function at step 0 while
multiplying parameter capacity without cold-tile starvation.
"""
from __future__ import annotations

from pathlib import Path
import torch

from .model import TilesConfig
from .pager import PageStore, fresh_state


def split_checkpoint(src_pages: Path, dst_pages: Path, factor: int = 2, jitter: float = 1e-3, seed: int = 7) -> TilesConfig:
    """Split a saved `src_pages` checkpoint by `factor` per wave bank into `dst_pages`."""
    if factor < 2:
        raise ValueError("factor must be >= 2")
    rec = torch.load(src_pages / "core.pt", map_location="cpu", weights_only=True)
    old_cfg = TilesConfig(**{k: rec["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in rec["cfg"]})
    new_n = old_cfg.n_tiles * factor
    new_cfg = TilesConfig(**{**vars(old_cfg), "n_tiles": new_n})

    g = torch.Generator().manual_seed(seed)
    core_sd = {k: v.clone() for k, v in rec["core"].items()}
    old_router = core_sd["router.weight"]  # [old_n, D]
    old_bank = old_cfg.n_tiles // old_cfg.waves
    new_rows = []
    for w in range(old_cfg.waves):
        for i in range(old_bank):
            row = old_router[w * old_bank + i]
            for c in range(factor):
                noise = torch.randn(row.shape, generator=g, dtype=row.dtype) * (jitter if c > 0 else 0.0)
                new_rows.append(row + noise)
    core_sd["router.weight"] = torch.stack(new_rows, dim=0)

    dst_pages.mkdir(parents=True, exist_ok=True)
    src_store = PageStore(src_pages)
    dst_store = PageStore(dst_pages)
    for w in range(old_cfg.waves):
        for i in range(old_bank):
            src_idx = w * old_bank + i
            if not src_store.path(src_idx).exists():
                continue
            tile_rec = src_store.load(src_idx, device=torch.device("cpu"))
            for c in range(factor):
                dst_idx = w * (old_bank * factor) + i * factor + c
                w_copy = {k: v.clone() for k, v in tile_rec["weights"].items()}
                if c > 0 and "w_down.weight" in w_copy:
                    w_copy["w_down.weight"] = w_copy["w_down.weight"] + torch.randn(
                        w_copy["w_down.weight"].shape, generator=g, dtype=w_copy["w_down.weight"].dtype
                    ) * jitter
                dst_store.save(dst_idx, {"weights": w_copy, "adam": fresh_state(), "seed": 1000 + dst_idx})

    new_adam = fresh_state()
    new_adam["names"] = rec["adam"]["names"]
    torch.save({"core": core_sd, "adam": new_adam, "cfg": vars(new_cfg)}, dst_pages / "core.pt")
    return new_cfg
