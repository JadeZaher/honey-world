"""Checkpoint serialization, construction, and page-backed loading for `TiledModel`."""
from __future__ import annotations

from pathlib import Path
import os
import shutil
from typing import TYPE_CHECKING

import torch

from .delta_pheromone import DeltaPheromoneConfig, DeltaPheromoneField
from .episodic import EpisodicConfig, EpisodicMemoryBank
from .model import Core, TilesConfig
from .pager import L2PageStore, PackedSlabStore, PageStore, ResidentCache
from .pheromone import PheromoneConfig, PheromoneField

if TYPE_CHECKING:
    from .step import TiledModel


def save_model(model: TiledModel, root: Path) -> None:
    """Flushes resident tiles and writes core parameters, optimizer state, fast-weight fields, and config."""
    root.mkdir(parents=True, exist_ok=True)
    model.close()
    if model.cache.store is not None:
        model.cache.store.flush()
    payload: dict = {"core": model.core.state_dict(), "adam": model.core_adam, "cfg": vars(model.cfg)}
    if model.pheromone is not None:
        payload["pheromone"] = {
            "cfg": vars(model.pheromone.cfg),
            "field": model.pheromone.field.detach().cpu(),
            "neg_field": model.pheromone.neg_field.detach().cpu(),
        }
    if model.delta_pheromone is not None:
        payload["delta_pheromone"] = {
            "cfg": vars(model.delta_pheromone.cfg),
            "S": model.delta_pheromone.S.detach().cpu(),
            "regions": model.delta_pheromone.regions.detach().cpu(),
            "active_flower": model.delta_pheromone.active_flower.detach().cpu(),
        }
    if model.episodic_mem is not None:
        payload["episodic"] = {"cfg": vars(model.episodic_mem.cfg)}
    if getattr(model, "patcher", None) is not None:
        payload["patcher"] = {"cfg": vars(model.patcher.cfg), "state": {k: v.detach().cpu() for k, v in model.patcher.state_dict().items()}}
    if getattr(model, "deliberation", None) is not None:
        payload["deliberation"] = {"cfg": vars(model.deliberation.cfg), "state": {k: v.detach().cpu() for k, v in model.deliberation.state_dict().items()}}
    if getattr(model, "hierarchy_opt", None) is not None:
        payload["hierarchy_opt"] = model.hierarchy_opt.state_dict()
    tmp = root / "core.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, root / "core.pt")


def copy_best_core(root: Path) -> None:
    """Atomically snapshots `core.pt` to `best_core.pt` for spike-guard rollback."""
    src = root / "core.pt"
    if src.exists():
        tmp = root / "best_core.pt.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, root / "best_core.pt")


def restore_best_core(root: Path) -> bool:
    """Atomically restores `best_core.pt` over `core.pt` if available."""
    best = root / "best_core.pt"
    if best.exists():
        tmp = root / "core.pt.tmp"
        shutil.copy2(best, tmp)
        os.replace(tmp, root / "core.pt")
        return True
    return False


def save_train_state(root: Path, state: dict) -> None:
    """Atomically persists trainer RNG, step counter, curve, offsets, and replay state."""
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "train_state.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, root / "train_state.pt")


def load_train_state(root: Path) -> dict | None:
    """Loads persisted trainer state if present."""
    path = root / "train_state.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def build(cfg: TilesConfig, root: Path | None, capacity: int, seed: int = 0,
          pheromone_cfg: PheromoneConfig | None = None, jepa_weight: float = 0.0,
          pheromone_streams: int = 1, detach_write: bool = False, l2_tiles: int = 0,
          delta_cfg: DeltaPheromoneConfig | None = None, delta_contrastive: float = 0.0,
          packed_slab: bool = False, quantized_adam: bool = False, core_lr_scale: float = 1.0,
          cautious_diff_adam: bool = False, stale_diff_adam: bool = False,
          episodic_cfg: EpisodicConfig | None = None) -> TiledModel:
    """A model over a page store (or in memory only when `root` is None) keeping `capacity` tiles resident."""
    from .step import TiledModel

    if root is None:
        store = None
    else:
        backing = PackedSlabStore(root) if (packed_slab or (root / "tiles.slab").exists()) else PageStore(root)
        store = L2PageStore(root, l2_tiles, backing=backing) if l2_tiles > 0 else backing
    field = PheromoneField(cfg.n_tiles, cfg.d_model, pheromone_cfg, batch_size=pheromone_streams) if pheromone_cfg is not None else None
    dfield = DeltaPheromoneField(cfg.n_tiles, delta_cfg, batch_size=pheromone_streams) if delta_cfg is not None else None
    ep_mem = EpisodicMemoryBank(cfg.waves, cfg.d_model, episodic_cfg, batch_size=pheromone_streams) if episodic_cfg is not None else None
    return TiledModel(cfg, Core(cfg, seed), ResidentCache(cfg, store, capacity), pheromone=field,
                      jepa_weight=jepa_weight, detach_write=detach_write, delta_pheromone=dfield,
                      delta_contrastive=delta_contrastive, quantized_adam=quantized_adam,
                      core_lr_scale=core_lr_scale, cautious_diff_adam=cautious_diff_adam,
                      stale_diff_adam=stale_diff_adam, episodic_mem=ep_mem)


def load(root: Path, capacity: int = 1 << 30, l2_tiles: int = 0, packed_slab: bool = False) -> TiledModel:
    """Rebuilds a saved model; tiles come back from the store page by page."""
    from .step import TiledModel

    record = torch.load(root / "core.pt", map_location="cpu", weights_only=True)
    config = TilesConfig(**{k: record["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in record["cfg"]})
    core = Core(config)
    core.load_state_dict(record["core"], strict=False)
    backing = PackedSlabStore(root) if (packed_slab or (root / "tiles.slab").exists()) else PageStore(root)
    store = L2PageStore(root, l2_tiles, backing=backing) if l2_tiles > 0 else backing
    cache = ResidentCache(config, store, capacity)
    p_field = None
    if "pheromone" in record:
        pr = record["pheromone"]
        pcfg = PheromoneConfig(**{k: pr["cfg"][k] for k in PheromoneConfig.__dataclass_fields__ if k in pr["cfg"]})
        p_field = PheromoneField(config.n_tiles, config.d_model, pcfg, batch_size=pr["field"].size(0))
        p_field.field.copy_(pr["field"])
        p_field.neg_field.copy_(pr["neg_field"])
    d_field = None
    if "delta_pheromone" in record:
        dr = record["delta_pheromone"]
        dcfg = DeltaPheromoneConfig(**{k: dr["cfg"][k] for k in DeltaPheromoneConfig.__dataclass_fields__ if k in dr["cfg"]})
        d_field = DeltaPheromoneField(config.n_tiles, dcfg, batch_size=dr["S"].size(0))
        d_field.S.copy_(dr["S"])
        if "regions" in dr and dr["regions"].shape == d_field.regions.shape:
            d_field.regions.copy_(dr["regions"])
        if "active_flower" in dr and dr["active_flower"].shape == d_field.active_flower.shape:
            d_field.active_flower.copy_(dr["active_flower"])
    ep_mem = None
    if "episodic" in record:
        er = record["episodic"]
        ecfg = EpisodicConfig(**{k: er["cfg"][k] for k in EpisodicConfig.__dataclass_fields__ if k in er["cfg"]})
        ep_mem = EpisodicMemoryBank(config.waves, config.d_model, ecfg, batch_size=1)
    elif config.episodic_slots > 0:
        ep_mem = EpisodicMemoryBank(config.waves, config.d_model, EpisodicConfig(slots=config.episodic_slots), batch_size=1)
    model = TiledModel(config, core, cache, pheromone=p_field, delta_pheromone=d_field, episodic_mem=ep_mem)
    expected_names = list(model.core_adam["names"])
    loaded_adam = dict(record["adam"])
    loaded_adam["names"] = expected_names
    model.core_adam = loaded_adam
    model._step_counter = int(loaded_adam.get("global_step", 0))
    if "patcher" in record or "deliberation" in record:
        from .deliberate import DeliberationConfig
        from .hierarchy import attach_hierarchy
        from .patcher import PatcherConfig

        p_cfg = PatcherConfig(**{k: record["patcher"]["cfg"][k] for k in PatcherConfig.__dataclass_fields__ if k in record["patcher"]["cfg"]}) if "patcher" in record else None
        d_cfg = DeliberationConfig(**{k: record["deliberation"]["cfg"][k] for k in DeliberationConfig.__dataclass_fields__ if k in record["deliberation"]["cfg"]}) if "deliberation" in record else None
        attach_hierarchy(model, patcher_cfg=p_cfg, delib_cfg=d_cfg)
        if "patcher" in record and model.patcher is not None:
            model.patcher.load_state_dict(record["patcher"]["state"], strict=False)
        if "deliberation" in record and model.deliberation is not None:
            model.deliberation.load_state_dict(record["deliberation"]["state"], strict=False)
        if "hierarchy_opt" in record and getattr(model, "hierarchy_opt", None) is not None:
            model.hierarchy_opt.load_state_dict(record["hierarchy_opt"])
    return model
