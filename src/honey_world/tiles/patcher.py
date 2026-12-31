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
        self.conv1 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, groups=cfg.d_model, bias=False)
        self.pw1 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.conv2 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, groups=cfg.d_model, bias=False)
        self.pw2 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.entropy_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.q_route = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_route = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.route_bias = nn.Parameter(torch.full((1,), -0.15))
        self.cross_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.decode_norm = nn.RMSNorm(cfg.d_model)
        self.decoder_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.cross_proj.weight, std=0.02)
        nn.init.normal_(self.pw1.weight, std=0.02)
        nn.init.normal_(self.pw2.weight, std=0.02)
        nn.init.eye_(self.q_route.weight)
        nn.init.eye_(self.k_route.weight)
        with torch.no_grad():
            self.q_route.weight.add_(torch.randn_like(self.q_route.weight) * 0.02)
            self.k_route.weight.add_(torch.randn_like(self.k_route.weight) * 0.02)
        self.decoder_head.weight = self.emb.weight

    def _local_encode(self, x: torch.Tensor) -> torch.Tensor:
        """Strictly causal local byte encoder: legacy GRU or parallel 2-layer depthwise-separable Conv1d (H-Net)."""
        if not self.cfg.hnet_mode:
            return self.local_gru(x)[0]
        y1 = F.silu(self.conv1(F.pad(x.transpose(1, 2), (3, 0)))).transpose(1, 2)
        h = x + self.pw1(y1)
        y2 = F.silu(self.conv2(F.pad(h.transpose(1, 2), (3, 0)))).transpose(1, 2)
        return h + self.pw2(y2)

    @staticmethod
    def _boundary_maps(boundaries: list[list[int]], t_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Build vectorized `(patch_idx [B, T], start_pos [B, P_len], p_len)` lookup tensors."""
        b_sz = len(boundaries)
        p_len = max(len(s) for s in boundaries)
        patch_idx = torch.zeros(b_sz, t_len, dtype=torch.long)
        start_pos = torch.zeros(b_sz, p_len, dtype=torch.long)
        for bi, starts in enumerate(boundaries):
            for pi, s in enumerate(starts):
                start_pos[bi, pi] = s
                e = starts[pi + 1] if pi + 1 < len(starts) else t_len
                if pi > 0:
                    patch_idx[bi, s:e] = pi
        return patch_idx.to(device), start_pos.to(device), p_len

    def route_probs(self, h: torch.Tensor) -> torch.Tensor:
        """Strictly causal H-Net cosine boundary probabilities centered with learnable `route_bias` in [B, T]."""
        q = F.normalize(self.q_route(h), dim=-1)
        k = F.normalize(self.k_route(h), dim=-1)
        d_cos = 0.5 * (1.0 - (q[:, 1:] * k[:, :-1]).sum(dim=-1))
        p_tail = torch.sigmoid(4.0 * (d_cos - 0.5) + self.route_bias)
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
        """Run local encoder + cosine router on `tokens` and return `(ratio_loss, actual_bytes_per_patch)`."""
        h = self._local_encode(self.emb(tokens))
        p = self.route_probs(h)
        return self.ratio_loss(p, boundaries)

    def aux_entropy_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """Next-byte supervision loss for `entropy_head` so boundary entropies track true byte uncertainty."""
        h = self._local_encode(self.emb(tokens))
        logits = self.entropy_head(h)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))

    @torch.no_grad()
    def patch_boundaries(self, tokens: torch.Tensor) -> list[list[int]]:
        """Return strictly prefix-invariant causal patch start indices per sequence in [B, T]."""
        b, t = tokens.shape
        h = self._local_encode(self.emb(tokens))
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
                    if span >= self.cfg.max_patch_bytes or row_p[ti] >= 0.5:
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
        h = self._local_encode(x)
        p_max = max(self.cfg.fixed_patches, max(len(b) for b in boundaries)) if self.cfg.fixed_patches > 0 else max(len(b) for b in boundaries)
        if self.cfg.hnet_mode:
            b_sz, t_len, d_sz = h.shape
            patch_idx, _, _ = self._boundary_maps(boundaries, t_len, h.device)
            sums = torch.zeros(b_sz, p_max, d_sz, device=h.device, dtype=h.dtype)
            sums.scatter_add_(1, patch_idx.unsqueeze(-1).expand(-1, -1, d_sz), h)
            cnts = torch.zeros(b_sz, p_max, 1, device=h.device, dtype=h.dtype)
            cnts.scatter_add_(1, patch_idx.unsqueeze(-1), torch.ones(b_sz, t_len, 1, device=h.device, dtype=h.dtype))
            return sums / cnts.clamp(min=1.0), boundaries
        out = torch.zeros(x.size(0), p_max, self.cfg.d_model, device=x.device, dtype=h.dtype)
        for bi, starts in enumerate(boundaries):
            for pi, s in enumerate(starts):
                e = starts[pi + 1] if pi + 1 < len(starts) else x.size(1)
                out[bi, pi] = h[bi, s:e].mean(dim=0)
        return out, boundaries

    def decode_bytes_with_probs(self, tokens_or_emb: torch.Tensor, patch_latents: torch.Tensor,
                                boundaries: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Causal local byte decoder returning `(logits, route_probs_or_None)` so callers reuse H-Net probs."""
        x = self.emb(tokens_or_emb) if tokens_or_emb.dtype in (torch.long, torch.int64, torch.int32) else tokens_or_emb
        h = self._local_encode(x)
        proj_lat = self.cross_proj(patch_latents)
        b_sz, t_len, d_sz = h.shape
        if self.cfg.hnet_mode:
            p = self.route_probs(h)
            patch_idx, start_pos, p_len = self._boundary_maps(boundaries, t_len, h.device)
            alpha_mat = p.gather(1, start_pos)
            bar = torch.zeros(b_sz, d_sz, device=h.device, dtype=h.dtype)
            bars = [bar]
            for pi in range(1, p_len):
                a = alpha_mat[:, pi : pi + 1]
                bar = a * proj_lat[:, pi - 1] + (1.0 - a) * bar
                bars.append(bar)
            bars_t = torch.stack(bars, dim=1)
            prev_ctx = bars_t.gather(1, patch_idx.unsqueeze(-1).expand(-1, -1, d_sz))
            logits = self.decoder_head(self.decode_norm(h + prev_ctx)) * (self.cfg.d_model ** -0.5)
            return logits, p
        prev_ctx = torch.zeros_like(h)
        for bi, starts in enumerate(boundaries):
            for pi in range(1, len(starts)):
                s = starts[pi]
                e = starts[pi + 1] if pi + 1 < len(starts) else t_len
                prev_ctx[bi, s:e] = proj_lat[bi, pi - 1]
        return self.decoder_head(self.decode_norm(h + prev_ctx)) * (self.cfg.d_model ** -0.5), None

    def decode_bytes(self, tokens_or_emb: torch.Tensor, patch_latents: torch.Tensor,
                     boundaries: list[list[int]]) -> torch.Tensor:
        """Strictly causal local byte decoder: byte `t` in patch `p` sees causal `h_t` + previous patch `Z_{p-1}`."""
        return self.decode_bytes_with_probs(tokens_or_emb, patch_latents, boundaries)[0]
