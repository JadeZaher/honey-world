"""Paged optimizer state: per-tile Adam on disk, an LRU resident cache of bounded size, and manual AdamW."""
from __future__ import annotations

from pathlib import Path

import torch

from .model import Tile, TilesConfig


def state_names(state: dict) -> list[str]:
    """Names of a tile's Adam moments that exist so far."""
    return [name for name in state["names"] if name in state]


def cpu_state(weights: dict) -> dict:
    """State dict moved to the CPU for writing."""
    return {name: tensor.detach().cpu() for name, tensor in weights.items()}


def cpu_adam(state: dict) -> dict:
    """Adam state moved to the CPU for writing."""
    return {**state, **{name: (m.detach().cpu(), v.detach().cpu()) for name in state_names(state) for m, v in [state[name]]}}


@torch.no_grad()
def adam_step(parameters: list[torch.Tensor], gradients: list[torch.Tensor], state: dict, lr: float, weight_decay: float,
              betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
    """One AdamW step in place, in torch.optim.AdamW's exact form; `state[name] = (m, v)`."""
    beta1, beta2 = betas
    state["step"] += 1
    step = state["step"]
    bias1, bias2 = 1 - beta1 ** step, 1 - beta2 ** step
    for name, p, g in zip(state["names"], parameters, gradients):
        if name not in state:
            state[name] = (torch.zeros_like(p), torch.zeros_like(p))
        m, v = state[name]
        m.mul_(beta1).add_(g, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        denom = (v.sqrt() / bias2 ** 0.5).add_(eps)
        p.add_(m / denom, alpha=-lr / bias1)
        p.mul_(1 - lr * weight_decay)


def tile_parameters(tile: Tile) -> list[torch.Tensor]:
    """A tile's trainable tensors in a fixed order; Adam state is keyed by the same order."""
    return [layer.weight for layer in (tile.q, tile.k, tile.v, tile.w_gate, tile.w_up, tile.w_down)] + [tile.norm.weight]


def fresh_state() -> dict:
    """An Adam state with no moments yet; moments are created lazily at the first step for a tensor."""
    return {"step": 0, "names": ["q", "k", "v", "w_gate", "w_up", "w_down", "norm"]}


class PageStore:
    """One file per tile under `root`; a missing file means the tile has never been saved."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.reads = self.writes = 0

    def path(self, index: int) -> Path:
        return self.root / f"tile-{index:02d}.pt"

    def load(self, index: int, device: torch.device | None = None) -> dict:
        self.reads += 1
        return torch.load(self.path(index), map_location=device or "cpu", weights_only=True)

    def save(self, index: int, record: dict) -> None:
        self.writes += 1
        self.root.mkdir(parents=True, exist_ok=True)
        torch.save(record, self.path(index))


class ResidentCache:
    """Holds at most `capacity` tiles; a page-in evicts the least recently used tile, writing it back if it changed."""

    def __init__(self, cfg: TilesConfig, store: PageStore | None, capacity: int) -> None:
        self.cfg, self.store, self.capacity = cfg, store, capacity
        self.tiles: dict[int, Tile] = {}
        self.adam: dict[int, dict] = {}
        self.dirty: set[int] = set()
        self.peak_resident = 0
        self.device = torch.device("cpu")

    def resident_bytes(self) -> int:
        """Bytes of tile tensors in memory."""
        moments = sum(t.numel() * t.element_size() for state in self.adam.values() for name in state_names(state) for t in state[name])
        return sum(p.numel() * p.element_size() for tile in self.tiles.values() for p in tile_parameters(tile)) + moments

    def get(self, index: int) -> Tile:
        """Returns the tile, paging it in from the store (or initialising it) when it is not resident."""
        if index not in self.tiles:
            if len(self.tiles) >= self.capacity:
                self.evict(next(iter(self.tiles)))  # dict order is least recently used first
            tile = Tile(self.cfg, seed=1000 + index)
            if self.store and self.store.path(index).exists():
                record = self.store.load(index, self.device)
                tile.load_state_dict(record["weights"])
                self.adam[index] = record["adam"]
            else:
                self.adam[index] = fresh_state()
            tile.to(self.device)
            self.adam[index] = {**self.adam[index], **{name: (m.to(self.device), v.to(self.device)) for name in state_names(self.adam[index]) for m, v in [self.adam[index][name]]}}
            self.tiles[index] = tile
            self.peak_resident = max(self.peak_resident, len(self.tiles))
        self.tiles[index] = self.tiles.pop(index)  # move to most recently used
        return self.tiles[index]

    def evict(self, index: int) -> None:
        """Writes a changed tile back, then forgets it."""
        if index in self.dirty and self.store:
            tile = self.tiles[index]
            self.store.save(index, {"weights": cpu_state(tile.state_dict()), "adam": cpu_adam(self.adam[index]), "seed": tile.seed})
        self.dirty.discard(index)
        self.adam.pop(index)
        del self.tiles[index]

    def mark_dirty(self, index: int) -> None:
        self.dirty.add(index)
