"""Stage 2: Tokenizer-Free Entropy Byte-Patching (BLT-style concept patches in Core).

Segments raw byte streams causally at predictive-entropy spikes (H(p_t) > threshold) into
variable-length concept patches, expanding a 256-slot tile window from ~45 words to ~220-400 words
while keeping raw bytes (0..255) as the sole external interface.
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
    entropy_threshold: float = 1.8  # bits; splits a new patch when local byte entropy exceeds this
    max_patch_bytes: int = 8


class EntropyBytePatcher(nn.Module):
    """Lightweight resident byte encoder that groups predictable byte runs into concept patches."""

    def __init__(self, cfg: PatcherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.local_gru = nn.GRU(cfg.d_model, cfg.d_model, batch_first=True)
        self.entropy_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.emb.weight, std=0.02)

    @torch.no_grad()
    def patch_boundaries(self, tokens: torch.Tensor) -> list[list[int]]:
        """Return strictly causal patch start indices per sequence in [B, T] based on local byte entropy."""
        h, _ = self.local_gru(self.emb(tokens))
        probs = F.softmax(self.entropy_head(h), dim=-1)
        ent_bits = -(probs * (probs + 1e-9).log2()).sum(dim=-1)  # [B, T]
        starts_all: list[list[int]] = []
        for bi in range(tokens.size(0)):
            starts = [0]
            last = 0
            for ti in range(1, tokens.size(1)):
                if (ti - last) >= self.cfg.max_patch_bytes or float(ent_bits[bi, ti - 1]) > self.cfg.entropy_threshold:
                    starts.append(ti)
                    last = ti
            starts_all.append(starts)
        return starts_all

    def encode_patches(self, tokens: torch.Tensor) -> tuple[torch.Tensor, list[list[int]]]:
        """Pool byte hidden states into [B, P_max, D] concept patch embeddings + boundary index lists."""
        h, _ = self.local_gru(self.emb(tokens))  # [B, T, D]
        boundaries = self.patch_boundaries(tokens)
        p_max = max(len(b) for b in boundaries)
        out = torch.zeros(tokens.size(0), p_max, self.cfg.d_model, device=tokens.device, dtype=h.dtype)
        for bi, starts in enumerate(boundaries):
            for pi, s in enumerate(starts):
                e = starts[pi + 1] if pi + 1 < len(starts) else tokens.size(1)
                out[bi, pi] = h[bi, s:e].mean(dim=0)
        return out, boundaries
