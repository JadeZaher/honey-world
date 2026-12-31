"""Stage 2: Tokenizer-Free Causal Entropy Byte-Patching (BLT / H-Net encoder + strictly causal local byte decoder).

References:
  - Pagnoni et al. (2024/2025), Byte Latent Transformer: Patches Scale Better Than Tokens.
  - Hwang, Wang & Gu (2025), Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (H-Net).

Guarantees strictly zero intra-patch and future-patch byte leakage: boundaries are chosen left-to-right
causally (`ent_bits[:, i-1]` depends only on `tokens[:, :i]`), and byte `t` inside patch `p` is decoded
from causal byte GRU state `h_t` plus the *previous completed* patch `Z_{p - 1}` (0 for `p = 0`).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PatcherConfig:
    vocab_size: int = 257
    d_model: int = 256
    entropy_threshold: float = 1.8
    max_patch_bytes: int = 8
    fixed_patches: int = 0  # >0 caps causal left-to-right scan at P patches and pads output to [B, P, D]
    hnet_mode: bool = False
    target_ratio: float = 4.0
    ratio_loss_weight: float = 0.03


class EntropyBytePatcher(nn.Module):
    """Resident local byte encoder, causal entropy or H-Net cosine boundary segmenter, and causal local byte decoder."""

    def __init__(self, cfg: PatcherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.local_gru = nn.GRU(cfg.d_model, cfg.d_model, batch_first=True)
        self.entropy_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.q_route = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_route = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.cross_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.decode_norm = nn.RMSNorm(cfg.d_model)
        self.decoder_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.cross_proj.weight, std=0.02)
        nn.init.eye_(self.q_route.weight)
        nn.init.eye_(self.k_route.weight)
        with torch.no_grad():
            self.q_route.weight.add_(torch.randn_like(self.q_route.weight) * 0.02)
            self.k_route.weight.add_(torch.randn_like(self.k_route.weight) * 0.02)
        self.decoder_head.weight = self.emb.weight

    def route_probs(self, h: torch.Tensor) -> torch.Tensor:
        """Strictly causal H-Net cosine boundary probabilities `p_t = 0.5 * (1 - cos(q_t, k_{t-1}))` in [B, T]."""
        q = F.normalize(self.q_route(h), dim=-1)
        k = F.normalize(self.k_route(h), dim=-1)
        p_tail = 0.5 * (1.0 - (q[:, 1:] * k[:, :-1]).sum(dim=-1)).clamp(0.0, 2.0)
        p0 = torch.ones(h.size(0), 1, device=h.device, dtype=h.dtype)
        return torch.cat([p0, p_tail], dim=1)

    def ratio_loss(self, p: torch.Tensor, boundaries: list[list[int]]) -> tuple[torch.Tensor, float]:
        """H-Net Eq. 10 differentiable compression-ratio load-balancing loss + empirical bytes/patch ratio."""
        n_tgt = float(self.cfg.target_ratio)
        b_mask = torch.zeros_like(p)
        total_patches = 0
        for bi, starts in enumerate(boundaries):
            total_patches += len(starts)
            for s in starts:
                if s < b_mask.size(1):
                    b_mask[bi, s] = 1.0
        f_val = b_mask.mean().detach()
        g_val = p.mean()
        coeff = n_tgt / max(n_tgt - 1.0, 1e-6)
        loss = self.cfg.ratio_loss_weight * coeff * ((n_tgt - 1.0) * f_val * g_val + (1.0 - f_val) * (1.0 - g_val))
        mean_patches = max(total_patches / max(len(boundaries), 1), 1.0)
        return loss, float(p.size(1) / mean_patches)

    def hnet_ratio_loss(self, tokens: torch.Tensor, boundaries: list[list[int]]) -> tuple[torch.Tensor, float]:
        """Run local GRU + cosine router on `tokens` and return `(ratio_loss, actual_bytes_per_patch)`."""
        h, _ = self.local_gru(self.emb(tokens))
        p = self.route_probs(h)
        return self.ratio_loss(p, boundaries)

    def aux_entropy_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """Next-byte supervision loss for `entropy_head` so boundary entropies track true byte uncertainty."""
        h, _ = self.local_gru(self.emb(tokens))
        logits = self.entropy_head(h)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))

    @torch.no_grad()
    def patch_boundaries(self, tokens: torch.Tensor) -> list[list[int]]:
        """Return strictly prefix-invariant causal patch start indices per sequence in [B, T]."""
        b, t = tokens.shape
        h, _ = self.local_gru(self.emb(tokens))
        max_p = self.cfg.fixed_patches if self.cfg.fixed_patches > 0 else t
        min_stride = max(1, (t + max_p - 1) // max_p) if self.cfg.fixed_patches > 0 else 1
        if self.cfg.hnet_mode:
            p = self.route_probs(h)
            starts_all: list[list[int]] = []
            for bi in range(b):
                starts = [0]
                last = 0
                row_p = p[bi].tolist()
                for ti in range(1, t):
                    if len(starts) >= max_p:
                        break
                    span = ti - last
                    if span >= self.cfg.max_patch_bytes or (span >= min_stride and row_p[ti] >= 0.5):
                        starts.append(ti)
                        last = ti
                starts_all.append(starts)
            return starts_all
        probs = F.softmax(self.entropy_head(h), dim=-1)
        ent_bits = -(probs * (probs + 1e-9).log2()).sum(dim=-1)
        starts_all = []
        for bi in range(b):
            starts = [0]
            last = 0
            for ti in range(1, t):
                if len(starts) >= max_p:
                    break
                span = ti - last
                if span >= self.cfg.max_patch_bytes or (span >= min_stride and float(ent_bits[bi, ti - 1]) > self.cfg.entropy_threshold):
                    starts.append(ti)
                    last = ti
            starts_all.append(starts)
        return starts_all

    def encode_patches(self, tokens: torch.Tensor) -> tuple[torch.Tensor, list[list[int]]]:
        """Pool causal byte states into [B, P_out, D] concept patch embeddings + boundary index lists."""
        return self.encode_from_embeddings(self.emb(tokens), self.patch_boundaries(tokens))

    def encode_from_embeddings(self, x: torch.Tensor, boundaries: list[list[int]]) -> tuple[torch.Tensor, list[list[int]]]:
        """Differentiable patch pooling from byte embeddings `x` [B, T, D] given causal `boundaries`."""
        h, _ = self.local_gru(x)
        p_max = max(self.cfg.fixed_patches, max(len(b) for b in boundaries)) if self.cfg.fixed_patches > 0 else max(len(b) for b in boundaries)
        out = torch.zeros(x.size(0), p_max, self.cfg.d_model, device=x.device, dtype=h.dtype)
        for bi, starts in enumerate(boundaries):
            for pi, s in enumerate(starts):
                e = starts[pi + 1] if pi + 1 < len(starts) else x.size(1)
                out[bi, pi] = h[bi, s:e].mean(dim=0)
        return out, boundaries

    def decode_bytes(self, tokens_or_emb: torch.Tensor, patch_latents: torch.Tensor,
                     boundaries: list[list[int]]) -> torch.Tensor:
        """Strictly causal local byte decoder: byte `t` in patch `p` sees causal `h_t` + previous patch `Z_{p-1}`."""
        x = self.emb(tokens_or_emb) if tokens_or_emb.dtype in (torch.long, torch.int64, torch.int32) else tokens_or_emb
        h, _ = self.local_gru(x)
        proj_lat = self.cross_proj(patch_latents)
        t_len = x.size(1)
        if self.cfg.hnet_mode:
            p = self.route_probs(h)
            prev_rows: list[torch.Tensor] = []
            for bi, starts in enumerate(boundaries):
                bar = torch.zeros_like(proj_lat[bi, 0])
                bars = [bar]
                p_bi = p[bi]
                for pi in range(1, len(starts)):
                    alpha = p_bi[starts[pi]]
                    bar = alpha * proj_lat[bi, pi - 1] + (1.0 - alpha) * bar
                    bars.append(bar)
                bars_t = torch.stack(bars, dim=0)
                patch_idx: list[int] = []
                for pi, s in enumerate(starts):
                    e = starts[pi + 1] if pi + 1 < len(starts) else t_len
                    patch_idx.extend([pi] * (e - s))
                idx_t = torch.tensor(patch_idx, dtype=torch.long, device=h.device)
                prev_rows.append(bars_t[idx_t])
            prev_ctx = torch.stack(prev_rows, dim=0)
            return self.decoder_head(self.decode_norm(h + prev_ctx)) * (self.cfg.d_model ** -0.5)
        prev_ctx = torch.zeros_like(h)
        for bi, starts in enumerate(boundaries):
            for pi in range(1, len(starts)):
                s = starts[pi]
                e = starts[pi + 1] if pi + 1 < len(starts) else t_len
                prev_ctx[bi, s:e] = proj_lat[bi, pi - 1]
        return self.decoder_head(self.decode_norm(h + prev_ctx)) * (self.cfg.d_model ** -0.5)
