"""Ant-colony stigmergic pheromone field for decentralized cross-window context in the tiled core.

Supports per-stream episodic slots `field` of shape [B, n_tiles, D] (or [n_tiles, D] when batch_size=1),
so independent story streams in a batch do not cross-contaminate or dilute each other's pheromone trails.
At each step:
  1. Trail following: router logits gain beta * (ctx @ P^T) / sqrt(D), and each tile attends to P[b, k]
     as a virtual prefix key/value token.
  2. Deposit: visited tile k deposits an RMS-normalized mean summary of stream b's outputs onto P[b, k].
  3. Evaporation: P <- (1 - decay) * P  (negative feedback; forgets stale context).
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
    """Decentralized, evaporating per-stream, per-tile memory substrate."""

    def __init__(self, n_tiles: int, d_model: int, cfg: PheromoneConfig | None = None,
                 device: torch.device | None = None, batch_size: int = 1) -> None:
        self.cfg = cfg or PheromoneConfig()
        self.n_tiles = n_tiles
        self.d_model = d_model
        self.batch_size = batch_size
        self.field = torch.zeros(batch_size, n_tiles, d_model, device=device)

    def to(self, device: torch.device) -> PheromoneField:
        self.field = self.field.to(device)
        return self

    def reset(self, batch_size: int | None = None) -> None:
        if batch_size is not None and batch_size != self.batch_size:
            self.batch_size = batch_size
            self.field = torch.zeros(batch_size, self.n_tiles, self.d_model, device=self.field.device)
        else:
            self.field.zero_()

    def _ensure_batch(self, b: int, device: torch.device) -> torch.Tensor:
        if self.field.device != device:
            self.field = self.field.to(device)
        if self.field.size(0) == b:
            return self.field
        if self.field.size(0) == 1:
            return self.field.expand(b, -1, -1)
        return self.field[:b] if self.field.size(0) > b else self.field.mean(dim=0, keepdim=True).expand(b, -1, -1)

    @torch.no_grad()
    def evaporate(self) -> None:
        """Apply global exponential evaporation P <- (1 - decay) * P."""
        self.field.mul_(1.0 - self.cfg.decay)

    @torch.no_grad()
    def deposit(self, tile: int, outputs: torch.Tensor, seq: torch.Tensor | None = None,
                salience: torch.Tensor | None = None) -> None:
        """Reinforce tile's pheromone vector per stream, weighted by token salience (e.g. surprisal)
        so rare entities/cues dominate over high-frequency pronouns and stopwords."""
        if outputs.numel() == 0:
            return
        scale = outputs.size(-1) ** 0.5 * 0.05

        def _pool(out_slice: torch.Tensor, sal_slice: torch.Tensor | None) -> torch.Tensor:
            if sal_slice is not None and sal_slice.numel() == out_slice.size(0):
                w = F.softmax(sal_slice.detach().float(), dim=0).unsqueeze(1)
                vec = (out_slice.detach() * w).sum(dim=0)
            else:
                vec = out_slice.detach().mean(dim=0)
            return F.normalize(vec, dim=0) * scale

        if seq is None or self.batch_size == 1:
            summary = _pool(outputs, salience)
            self.field[:, tile].add_(summary.to(self.field.device), alpha=self.cfg.deposit_rate)
            return
        for bi in range(self.batch_size):
            mask = seq == bi
            if not mask.any():
                continue
            sal_b = salience[mask] if salience is not None else None
            summary = _pool(outputs[mask], sal_b)
            self.field[bi, tile].add_(summary.to(self.field.device), alpha=self.cfg.deposit_rate)

    def route_affinity(self, ctx: torch.Tensor) -> torch.Tensor:
        """ACO trail-following bias [B, T, n_tiles] from scaled dot product with per-stream P."""
        if self.cfg.route_bias == 0.0:
            return torch.zeros(*ctx.shape[:-1], self.n_tiles, device=ctx.device, dtype=ctx.dtype)
        b, _, d = ctx.shape
        p = self._ensure_batch(b, ctx.device)  # [B, n_tiles, D]
        return torch.bmm(ctx, p.transpose(1, 2)) * (self.cfg.route_bias * (d ** -0.5))

    def tile_context(self, tile: int, device: torch.device, batch_size: int | None = None) -> torch.Tensor:
        """Return tile's current pheromone vector(s): [B, D] if batch_size > 1 else [D]."""
        b = batch_size or self.batch_size
        p = self._ensure_batch(b, device)[:, tile]  # [B, D]
        return p[0] if b == 1 else p
