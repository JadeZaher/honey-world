"""Contextual Delta-Rule / Householder Fast-Weight Matrix Pheromones (S in R^{B x N_tiles x r x r}).

Incorporates:
  - Gated DeltaNet / DeltaProduct sequential Householder contractions (Yang et al., ICLR 2025; Siems et al., 2025):
    S <- S (I - beta_j k_j k_j^T) + beta_j v_j k_j^T with ||k_j||_2 = 1 and beta_j in (0, alpha) subset (0, 1).
  - Titans causal surprise momentum (Behrouz et al., Google Research 2025): exponential envelope before sparse top-k.
  - Mushroom-body isolated flower compartments M_f + NE-style DOC_END (0x03) regime reset (Yu & Dayan, 2005).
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
    alpha: float = 0.20
    center_streams: bool = True
    sparse_topk: int = 0
    flower_regions: int = 1
    householder: bool = False
    surprise_momentum: float = 0.0
    reset_on_doc_end: bool = False


def causal_surprise_envelope(sal: torch.Tensor, momentum: float) -> torch.Tensor:
    """Out-of-place causal exponential momentum U_t = eta * U_{t-1} + (1 - eta) * s_t along 1D stream positions."""
    if momentum <= 0.0 or sal.numel() <= 1:
        return sal
    eta = min(max(momentum, 0.0), 0.98)
    acc = sal[0]
    items = [acc]
    for i in range(1, sal.numel()):
        acc = eta * acc + (1.0 - eta) * sal[i]
        items.append(acc)
    return torch.stack(items, dim=0)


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
        self.active_flower = torch.zeros(batch_size, dtype=torch.long, device=device)

    def to(self, device: torch.device) -> DeltaPheromoneField:
        self.S = self.S.to(device)
        self.regions = self.regions.to(device)
        self.active_flower = self.active_flower.to(device)
        return self

    def reset(self, batch_size: int | None = None) -> None:
        """Zero all fast associative matrices across `batch_size` streams."""
        b = batch_size if batch_size is not None else self.batch_size
        dev = self.S.device
        self.batch_size = b
        self.S = torch.zeros(b, self.n_tiles, self.rank, self.rank, device=dev)
        self.regions = torch.zeros(b, self.n_regions, self.n_tiles, self.rank, self.rank, device=dev)
        self.active_flower = torch.zeros(b, dtype=torch.long, device=dev)

    def tile_matrix(self, tile: int, device: torch.device, batch_size: int) -> torch.Tensor:
        """Return S[:, tile] of shape [B, r, r] on `device`."""
        if self.S.device != device:
            self.to(device)
        if self.S.size(0) == batch_size:
            return self.S[:, tile]
        if self.S.size(0) == 1:
            return self.S[:, tile].expand(batch_size, -1, -1)
        return self.S[:batch_size, tile] if self.S.size(0) > batch_size else self.S[:, tile].mean(0, keepdim=True).expand(batch_size, -1, -1)

    def read(self, tile_s: torch.Tensor, q: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """Content-addressed readout: m_i = S[seq_i, tile] @ q_i -> [n, r]."""
        return torch.bmm(tile_s[seq], q.unsqueeze(-1)).squeeze(-1)

    def _compose_regions(self, reg: torch.Tensor, flower_ids: torch.Tensor | None) -> torch.Tensor:
        """Compartment-specific readout: 85% active flower compartment + 15% active-region cross-pollination."""
        active = (reg.detach().abs().sum(dim=(2, 3, 4), keepdim=True) > 0).float()
        mean_act = reg.sum(dim=1) / active.sum(dim=1).clamp_min(1.0)
        if flower_ids is None:
            return mean_act
        b_reg = reg.size(0)
        f_aligned = flower_ids[:b_reg] if flower_ids.numel() >= b_reg else flower_ids.expand(b_reg)
        f_idx = (f_aligned.to(reg.device) % self.n_regions).view(b_reg, 1, 1, 1, 1).expand(b_reg, 1, self.n_tiles, self.rank, self.rank)
        own = reg.gather(1, f_idx).squeeze(1)
        return 0.85 * own + 0.15 * mean_act

    def refresh_flower_view(self, flower_ids: torch.Tensor | None) -> None:
        """Switch active readout compartment without mutating stored region memories."""
        if self.n_regions <= 1 or flower_ids is None:
            return
        b_reg = self.regions.size(0)
        f_aligned = flower_ids[:b_reg] if flower_ids.numel() >= b_reg else flower_ids.expand(b_reg)
        self.active_flower = f_aligned.detach().to(self.S.device) % self.n_regions
        self.S = self._compose_regions(self.regions.detach(), self.active_flower)

    def update_out_of_place(
        self,
        staged: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
        w_pk: nn.Linear,
        w_pv: nn.Linear,
        w_beta: nn.Linear,
        detach: bool = False,
        salience_list: list[torch.Tensor] | None = None,
        flower_ids: torch.Tensor | None = None,
        doc_end_mask: torch.Tensor | None = None,
    ) -> None:
        """Out-of-place fast-weight update with optional Householder contractions, surprise momentum, and 0x03 reset."""
        if staged and self.S.device != staged[0][1].device:
            self.to(staged[0][1].device)
        rho = self.cfg.decay
        alpha = min(self.cfg.alpha, 0.95) if self.cfg.householder else self.cfg.alpha
        topk = self.cfg.sparse_topk
        keep_mask = None
        if self.cfg.reset_on_doc_end and doc_end_mask is not None:
            dm = doc_end_mask[:self.batch_size] if doc_end_mask.numel() >= self.batch_size else doc_end_mask.any().expand(self.batch_size)
            keep_mask = (~dm.to(self.S.device)).float()
        base = self.S.detach() * (1.0 - rho)
        reg_base = self.regions.detach() * (1.0 - rho)
        if keep_mask is not None:
            base = base * keep_mask.view(-1, 1, 1, 1)
            reg_base = reg_base * keep_mask.view(-1, 1, 1, 1, 1)
        delta = torch.zeros_like(base)
        reg_delta = torch.zeros_like(reg_base)
        for idx_s, (tile, att_d, out_d, seq) in enumerate(staged):
            if att_d.numel() == 0:
                continue
            k = F.normalize(w_pk(att_d), dim=-1)
            v = torch.tanh(w_pv(out_d))
            beta = torch.sigmoid(w_beta(att_d))
            sal = salience_list[idx_s] if salience_list is not None else None
            if detach:
                k, v, beta = k.detach(), v.detach(), beta.detach()
            for bi in range(self.batch_size):
                mask = torch.ones_like(seq, dtype=torch.bool) if self.batch_size == 1 else (seq == bi)
                if not mask.any():
                    continue
                kb, vb, bb = k[mask], v[mask], beta[mask]
                if topk > 0 and kb.size(0) > topk:
                    raw_score = sal[mask] if sal is not None else bb.squeeze(-1)
                    score = causal_surprise_envelope(raw_score, self.cfg.surprise_momentum)
                    keep = score.topk(topk).indices.sort().values
                    kb, vb, bb = kb[keep], vb[keep], bb[keep]
                f_id = int(flower_ids[min(bi, flower_ids.numel() - 1)]) % self.n_regions if flower_ids is not None else 0
                target_base = reg_base[bi, f_id, tile] if self.n_regions > 1 else base[bi, tile]
                if self.cfg.householder:
                    s_cur = target_base
                    for j in range(kb.size(0)):
                        bj = alpha * bb[j]
                        pred_j = torch.mv(s_cur, kb[j])
                        s_cur = s_cur + torch.outer(bj * (vb[j] - pred_j), kb[j])
                    upd_total = s_cur - target_base
                else:
                    pred = kb @ target_base.T
                    err = (vb - pred) * bb
                    upd_total = alpha * ((err.T @ kb) / max(kb.size(0), 1))
                if self.n_regions > 1:
                    reg_delta[bi, f_id, tile] = reg_delta[bi, f_id, tile] + upd_total
                else:
                    delta[bi, tile] = delta[bi, tile] + upd_total
        if flower_ids is not None and flower_ids.numel() >= 1:
            f_al = flower_ids[:self.batch_size] if flower_ids.numel() >= self.batch_size else flower_ids.expand(self.batch_size)
            self.active_flower = f_al.detach().to(self.S.device) % self.n_regions
        if self.n_regions > 1:
            self.regions = reg_base + reg_delta
            self.S = self._compose_regions(self.regions, self.active_flower)
        else:
            if self.cfg.center_streams and self.batch_size > 1 and keep_mask is None:
                delta = delta - delta.mean(dim=0, keepdim=True)
            self.S = base + delta
