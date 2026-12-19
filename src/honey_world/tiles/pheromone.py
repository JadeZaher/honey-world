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
    neg_weight: float = 0.50


class PheromoneField:
    """Dual-channel (positive attractive + negative repellent) per-stream, per-tile memory substrate."""

    def __init__(self, n_tiles: int, d_model: int, cfg: PheromoneConfig | None = None,
                 device: torch.device | None = None, batch_size: int = 1) -> None:
        self.cfg = cfg or PheromoneConfig()
        self.n_tiles = n_tiles
        self.d_model = d_model
        self.batch_size = batch_size
        self.field = torch.zeros(batch_size, n_tiles, d_model, device=device)      # P+ (attractive)
        self.neg_field = torch.zeros(batch_size, n_tiles, d_model, device=device)  # P- (repellent / no-entry)

    def to(self, device: torch.device) -> PheromoneField:
        self.field = self.field.to(device)
        self.neg_field = self.neg_field.to(device)
        return self

    def reset(self, batch_size: int | None = None) -> None:
        if batch_size is not None and batch_size != self.batch_size:
            self.batch_size = batch_size
            self.field = torch.zeros(batch_size, self.n_tiles, self.d_model, device=self.field.device)
            self.neg_field = torch.zeros(batch_size, self.n_tiles, self.d_model, device=self.field.device)
        else:
            self.field.zero_()
            self.neg_field.zero_()

    def _net_field(self, b: int, device: torch.device) -> torch.Tensor:
        if self.field.device != device:
            self.to(device)
        net = self.field - self.cfg.neg_weight * self.neg_field
        if net.size(0) == b:
            return net
        if net.size(0) == 1:
            return net.expand(b, -1, -1)
        return net[:b] if net.size(0) > b else net.mean(dim=0, keepdim=True).expand(b, -1, -1)

    def _ensure_batch(self, b: int, device: torch.device) -> torch.Tensor:
        return self._net_field(b, device)

    @torch.no_grad()
    def evaporate(self) -> None:
        """Apply global exponential evaporation to both positive and negative trails."""
        self.field.mul_(1.0 - self.cfg.decay)
        self.neg_field.mul_(1.0 - self.cfg.decay)

    @torch.no_grad()
    def deposit(self, tile: int, outputs: torch.Tensor, seq: torch.Tensor | None = None,
                salience: torch.Tensor | None = None, neg_salience: torch.Tensor | None = None) -> None:
        """Reinforce P+ with high-salience (distinctive/confident/surprising) outputs and P- with
        negative/repellent signals (low-distinctiveness, repetitive, or confused-routing outputs)."""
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
            self.field[:, tile].add_(_pool(outputs, salience).to(self.field.device), alpha=self.cfg.deposit_rate)
            if neg_salience is not None:
                self.neg_field[:, tile].add_(_pool(outputs, neg_salience).to(self.neg_field.device), alpha=self.cfg.deposit_rate)
            return
        for bi in range(self.batch_size):
            mask = seq == bi
            if not mask.any():
                continue
            sal_b = salience[mask] if salience is not None else None
            self.field[bi, tile].add_(_pool(outputs[mask], sal_b).to(self.field.device), alpha=self.cfg.deposit_rate)
            if neg_salience is not None:
                self.neg_field[bi, tile].add_(_pool(outputs[mask], neg_salience[mask]).to(self.neg_field.device), alpha=self.cfg.deposit_rate)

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

    def update_after_step(self, staged: list, diff_active: bool, write_proj: torch.nn.Linear | None,
                          write_gate: torch.nn.Linear | None, detach_write: bool, d_model: int,
                          all_doc_end: bool = False, stream_count: int = 1) -> None:
        """Post-`adam_step` 1-step differentiable or standard deposit+evaporate update across staged tiles."""
        if diff_active and write_proj is not None and write_gate is not None:
            rho = self.cfg.decay
            base_pos, base_neg = self.field.detach() * (1.0 - rho), self.neg_field.detach() * (1.0 - rho)
            pos_delta, neg_delta = torch.zeros_like(base_pos), torch.zeros_like(base_neg)
            d_scale = d_model ** 0.5 * 0.05 * max(rho, 0.05)
            for tile, out_d, s, ps, ns in staged:
                if out_d.numel() == 0:
                    continue
                u_dir = F.normalize(out_d + write_proj(out_d), dim=-1)
                gate = torch.sigmoid(write_gate(out_d))
                if detach_write:
                    u_dir, gate = u_dir.detach(), gate.detach()
                for bi in range(self.batch_size):
                    mask = torch.ones_like(s, dtype=torch.bool) if self.batch_size == 1 else (s == bi)
                    if not mask.any():
                        continue
                    w_pos, w_neg = F.softmax(ps[mask], dim=0).unsqueeze(-1), F.softmax(ns[mask], dim=0).unsqueeze(-1)
                    pos_delta[bi, tile] = pos_delta[bi, tile] + d_scale * (w_pos * gate[mask] * u_dir[mask]).sum(dim=0)
                    neg_delta[bi, tile] = neg_delta[bi, tile] + d_scale * (w_neg * (1.0 - gate[mask]) * u_dir[mask].detach()).sum(dim=0)
            self.field, self.neg_field = base_pos + pos_delta, base_neg + neg_delta
        else:
            for tile, out_d, s, ps, ns in staged:
                self.deposit(tile, out_d, seq=s, salience=ps, neg_salience=ns)
            self.evaporate()
        if all_doc_end:
            self.reset(stream_count)


class PheromoneBank:
    """Multi-species, multi-timescale pheromone bank (route, act, pred, alarm, and flower-tagged channels)."""

    DEFAULT_DECAYS: dict[str, float] = {"route": 0.10, "act": 0.25, "pred": 0.03, "alarm": 0.35}

    def __init__(self, n_tiles: int, d_model: int, batch_size: int = 1,
                 decays: dict[str, float] | None = None, device: torch.device | None = None) -> None:
        self.n_tiles, self.d_model, self.batch_size = n_tiles, d_model, batch_size
        spec = decays or self.DEFAULT_DECAYS
        self.channels: dict[str, PheromoneField] = {
            name: PheromoneField(n_tiles, d_model, PheromoneConfig(decay=rho), device=device, batch_size=batch_size)
            for name, rho in spec.items()
        }

    def flower_channel(self, flower: str, decay: float = 0.01) -> PheromoneField:
        """Return (or lazily allocate) a slow-evaporating flower-tagged cue pheromone channel."""
        key = f"flower:{flower}"
        if key not in self.channels:
            dev = next(iter(self.channels.values())).field.device
            self.channels[key] = PheromoneField(self.n_tiles, self.d_model, PheromoneConfig(decay=decay),
                                                device=dev, batch_size=self.batch_size)
        return self.channels[key]

    @torch.no_grad()
    def evaporate_all(self) -> None:
        """Evaporate every pheromone species at its own timescale."""
        for ch in self.channels.values():
            ch.evaporate()

