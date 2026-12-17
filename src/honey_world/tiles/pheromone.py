"""Ant-colony stigmergic pheromone field for decentralized cross-window context in the tiled core.

Each tile k owns a compact pheromone vector P[k] in R^D (always resident in O(N_tiles * D) memory).
At each step:
  1. Evaporation: P <- (1 - decay) * P  (negative feedback; forgets stale context).
  2. Trail following: router logits gain beta * (ctx @ P^T) / sqrt(D), and each tile attends to P[k]
     as a virtual prefix key/value token.
  3. Deposit: visited tile k deposits a normalized mean summary of its output onto P[k] (detached
     across steps so memory stays O(1) bounded).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PheromoneConfig:
    decay: float = 0.10
    deposit_rate: float = 0.25
    route_bias: float = 0.50


class PheromoneField:
    """Decentralized, evaporating per-tile memory substrate."""

    def __init__(self, n_tiles: int, d_model: int, cfg: PheromoneConfig | None = None,
                 device: torch.device | None = None) -> None:
        self.cfg = cfg or PheromoneConfig()
        self.field = torch.zeros(n_tiles, d_model, device=device)

    def to(self, device: torch.device) -> PheromoneField:
        self.field = self.field.to(device)
        return self

    def reset(self) -> None:
        self.field.zero_()

    @torch.no_grad()
    def evaporate(self) -> None:
        """Apply global exponential evaporation P <- (1 - decay) * P."""
        self.field.mul_(1.0 - self.cfg.decay)

    @torch.no_grad()
    def deposit(self, tile: int, outputs: torch.Tensor) -> None:
        """Reinforce tile's pheromone vector with the RMS-normalized mean of its visited outputs."""
        if outputs.numel() == 0:
            return
        summary = outputs.detach().mean(dim=0)
        summary = F.normalize(summary, dim=0) * (summary.numel() ** 0.5 * 0.05)
        self.field[tile].add_(summary, alpha=self.cfg.deposit_rate)

    def route_affinity(self, ctx: torch.Tensor) -> torch.Tensor:
        """ACO trail-following bias [..., n_tiles] from cosine-scaled dot product with P."""
        if self.cfg.route_bias == 0.0:
            return torch.zeros(*ctx.shape[:-1], self.field.size(0), device=ctx.device, dtype=ctx.dtype)
        d = ctx.size(-1)
        return (ctx @ self.field.to(ctx.device).T) * (self.cfg.route_bias * (d ** -0.5))

    def tile_context(self, tile: int, device: torch.device) -> torch.Tensor:
        """Return tile's current pheromone vector [D] on `device`."""
        return self.field[tile].to(device)
