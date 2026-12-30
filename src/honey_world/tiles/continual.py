"""Continual pretraining primitives: WSD LR schedule, surprise-gated step skipping, and micro-replay reservoir."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ContinualConfig:
    wsd_warmup: int = 0
    wsd_stable: int = 0
    wsd_decay: int = 0
    wsd_min_lr_ratio: float = 0.1
    surprise_threshold_bpb: float = 0.0
    replay_capacity: int = 0
    replay_ratio: float = 0.25
    core_lr_scale: float = 1.0


def wsd_lr(base_lr: float, step: int, cfg: ContinualConfig) -> float:
    """Warmup-Stable-Decay (cyclical) learning rate schedule for infinite-horizon continual pretraining."""
    cycle = cfg.wsd_warmup + cfg.wsd_stable + cfg.wsd_decay
    if cycle <= 0:
        return base_lr
    pos = (step - 1) % cycle
    if cfg.wsd_warmup > 0 and pos < cfg.wsd_warmup:
        return base_lr * float(pos + 1) / float(cfg.wsd_warmup)
    pos -= cfg.wsd_warmup
    if pos < cfg.wsd_stable:
        return base_lr
    pos -= cfg.wsd_stable
    if cfg.wsd_decay <= 0:
        return base_lr
    frac = min(1.0, float(pos + 1) / float(cfg.wsd_decay))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    return base_lr * (cfg.wsd_min_lr_ratio + (1.0 - cfg.wsd_min_lr_ratio) * cosine)


class MicroReplayBuffer:
    """Fixed-size ring/reservoir buffer of high-surprise token windows for sleep-consolidation replay."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity = max(0, capacity)
        self.rng = np.random.default_rng(seed)
        self.windows: list[np.ndarray] = []
        self.seen = 0

    def add(self, tokens: torch.Tensor) -> None:
        if self.capacity <= 0:
            return
        arr = tokens.detach().cpu().numpy()
        for row in arr:
            self.seen += 1
            if len(self.windows) < self.capacity:
                self.windows.append(row.copy())
            else:
                j = int(self.rng.integers(0, self.seen))
                if j < self.capacity:
                    self.windows[j] = row.copy()

    def mix(self, batch: torch.Tensor, ratio: float) -> torch.Tensor:
        """Replace `ratio` fraction of rows in `batch` with historical high-surprise windows."""
        if self.capacity <= 0 or not self.windows or ratio <= 0.0:
            return batch
        n_replay = min(len(self.windows), max(1, int(round(batch.size(0) * ratio))))
        if n_replay >= batch.size(0):
            n_replay = max(0, batch.size(0) - 1)
        if n_replay <= 0:
            return batch
        idx = self.rng.choice(len(self.windows), size=n_replay, replace=False)
        replayed = torch.from_numpy(np.stack([self.windows[i] for i in idx]).astype(np.int64)).to(batch.device)
        out = batch.clone()
        out[-n_replay:] = replayed
        return out

    def state_dict(self) -> dict:
        buf = np.stack(self.windows) if self.windows else np.empty((0,), dtype=np.int64)
        return {"capacity": self.capacity, "seen": self.seen, "windows": buf, "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        self.seen = int(state["seen"])
        buf = state["windows"]
        self.windows = [row.copy() for row in buf] if len(buf) > 0 else []
        self.rng.bit_generator.state = state["rng_state"]
