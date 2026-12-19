"""Arm P2 Rev 2: Contextual Delta-Rule Fast-Weight Matrix Pheromones (S in R^{B x N_tiles x r x r}).

Replaces O(1)-capacity vector trails with per-tile, per-stream associative matrices S[b, k] in R^{r x r}:
  - Content-addressed readout: m_i = w_po(S[b, k] @ normalize(w_pq(attended_i)))
  - Error-correcting Delta deposit: S <- (1 - decay) * S + alpha * mean_i(beta_i * (v_i - S k_i) outer k_i)
  - Supports 1-step differentiable cross-window credit into (w_pk, w_pv, w_beta) with 0 extra paged tiles.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DeltaPheromoneConfig:
    rank: int = 32
    decay: float = 0.05
    alpha: float = 0.50
    center_streams: bool = True
    sparse_topk: int = 0       # Stage 1 B1 fix: >0 writes only top-k highest-salience tokens per stream/window
    flower_regions: int = 1    # Stage 1 D1 fix: isolated memory regions M_f per flower family


class DeltaPheromoneField:
    """Per-stream, per-tile low-rank associative fast-weight matrix substrate S[B, N_tiles, r, r]."""

    def __init__(self, n_tiles: int, cfg: DeltaPheromoneConfig | None = None,
                 device: torch.device | None = None, batch_size: int = 1) -> None:
        self.cfg = cfg or DeltaPheromoneConfig()
        self.n_tiles = n_tiles
        self.rank = self.cfg.rank
        self.batch_size = batch_size
        self.n_regions = max(1, self.cfg.flower_regions)
        self.S = torch.zeros(batch_size, n_tiles, self.rank, self.rank, device=device)
        self.regions = torch.zeros(batch_size, self.n_regions, n_tiles, self.rank, self.rank, device=device)

    def to(self, device: torch.device) -> DeltaPheromoneField:
        self.S = self.S.to(device)
        self.regions = self.regions.to(device)
        return self

    def reset(self, batch_size: int | None = None) -> None:
        b = batch_size if batch_size is not None else self.batch_size
        self.batch_size = b
        self.S = torch.zeros(b, self.n_tiles, self.rank, self.rank, device=self.S.device)
        self.regions = torch.zeros(b, self.n_regions, self.n_tiles, self.rank, self.rank, device=self.S.device)

    def tile_matrix(self, tile: int, device: torch.device, batch_size: int) -> torch.Tensor:
        """Return S[:, tile] of shape [B, r, r] on `device`."""
        if self.S.device != device:
            self.S = self.S.to(device)
        if self.S.size(0) == batch_size:
            return self.S[:, tile]
        if self.S.size(0) == 1:
            return self.S[:, tile].expand(batch_size, -1, -1)
        return self.S[:batch_size, tile] if self.S.size(0) > batch_size else self.S[:, tile].mean(0, keepdim=True).expand(batch_size, -1, -1)

    def read(self, tile_s: torch.Tensor, q: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """Content-addressed readout: m_i = S[seq_i, tile] @ q_i -> [n, r]."""
        return torch.bmm(tile_s[seq], q.unsqueeze(-1)).squeeze(-1)

    def update_out_of_place(
        self,
        staged: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
        w_pk: nn.Linear,
        w_pv: nn.Linear,
        w_beta: nn.Linear,
        detach: bool = False,
        salience_list: list[torch.Tensor] | None = None,
        flower_ids: torch.Tensor | None = None,
    ) -> None:
        """Out-of-place Delta-Rule update after Core adam_step, globally detaching t-2 graphs.
        Supports Stage 1 B1 sparse top-k writes and D1 isolated flower regions."""
        rho = self.cfg.decay
        alpha = self.cfg.alpha
        topk = self.cfg.sparse_topk
        base = self.S.detach() * (1.0 - rho)
        delta = torch.zeros_like(base)
        reg_base = self.regions.detach() * (1.0 - rho)
        reg_delta = torch.zeros_like(reg_base)
        for idx_s, (tile, att_d, out_d, seq) in enumerate(staged):
            if att_d.numel() == 0:
                continue
            k = F.normalize(w_pk(att_d), dim=-1)               # [n, r]
            v = torch.tanh(w_pv(out_d))                        # [n, r]
            beta = torch.sigmoid(w_beta(att_d))                # [n, 1]
            sal = salience_list[idx_s] if salience_list is not None else None
            if detach:
                k, v, beta = k.detach(), v.detach(), beta.detach()
            for bi in range(self.batch_size):
                mask = seq == bi
                if not mask.any():
                    continue
                kb, vb, bb = k[mask], v[mask], beta[mask]
                if topk > 0 and kb.size(0) > topk:
                    score = sal[mask] if sal is not None else bb.squeeze(-1)
                    keep = score.topk(topk).indices
                    kb, vb, bb = kb[keep], vb[keep], bb[keep]
                f_id = int(flower_ids[bi]) % self.n_regions if flower_ids is not None else 0
                target_base = reg_base[bi, f_id, tile] if self.n_regions > 1 else base[bi, tile]
                pred = kb @ target_base.T                      # [n_b, r]
                err = (vb - pred) * bb                         # [n_b, r]
                upd = (err.T @ kb) / max(kb.size(0), 1)        # [r, r]
                if self.n_regions > 1:
                    reg_delta[bi, f_id, tile] = reg_delta[bi, f_id, tile] + alpha * upd
                else:
                    delta[bi, tile] = delta[bi, tile] + alpha * upd
        if self.n_regions > 1:
            if self.cfg.center_streams and self.batch_size > 1:
                reg_delta = reg_delta - reg_delta.mean(dim=0, keepdim=True)
            self.regions = reg_base + reg_delta
            active = (self.regions.detach().abs().sum(dim=(2, 3, 4), keepdim=True) > 0).float()
            self.S = self.regions.sum(dim=1) / active.sum(dim=1).clamp_min(1.0)
        else:
            if self.cfg.center_streams and self.batch_size > 1:
                delta = delta - delta.mean(dim=0, keepdim=True)
            self.S = base + delta
