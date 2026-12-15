"""Tiled core: resident core parameters, one tile, and additive visits (h = embedding + sum of visited tile outputs).

Design rationale is in docs/TILED-CORE-SPEC.md. Additive, input-independent visits are what make exact
per-tile credit possible with a bounded resident set: each tile's gradient depends only on its own forward
pass and the gradient at the residual of the positions it visited.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TilesConfig:
    vocab_size: int = 257
    d_model: int = 256
    n_tiles: int = 8
    visits: int = 4
    ffn_mult: int = 4


class Tile(nn.Module):
    """Self-contained block: attention over the context rows (from the shared embedding), then a gated FFN."""

    def __init__(self, cfg: TilesConfig, seed: int) -> None:
        super().__init__()
        d = cfg.d_model
        self.seed = seed
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.norm = nn.RMSNorm(d)
        self.w_gate, self.w_up = (nn.Linear(d, d * cfg.ffn_mult, bias=False) for _ in range(2))
        self.w_down = nn.Linear(d * cfg.ffn_mult, d, bias=False)
        self.reset()

    def reset(self) -> None:
        """Initialises from the tile's own seed, so a tile is identical whether built fresh or paged in."""
        torch.manual_seed(self.seed)
        for layer in (self.q, self.k, self.v, self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(layer.weight, std=0.02)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor, ctx_seq: torch.Tensor, width: int) -> torch.Tensor:
        """`x` [n, D] inputs of visited positions; `ctx` [m, D] all context rows; `seq`/`pos` of each
        visited position; `ctx_seq` of each context row and `width` rows per sequence. A position attends
        to rows of its own sequence at or before it."""
        ctx_pos = torch.arange(width, device=x.device).repeat(ctx_seq.size(0) // width)
        allowed = (seq.unsqueeze(1) == ctx_seq.unsqueeze(0)) & (ctx_pos.unsqueeze(0) <= pos.unsqueeze(1))  # [n, m]
        scores = (self.q(x) @ self.k(ctx).T) * x.size(-1) ** -0.5
        attended = (scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ self.v(ctx))
        h = self.norm(x + attended)
        return attended + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class Core(nn.Module):
    """Always-resident parameters: byte embedding, router, final norm and tied output head."""

    def __init__(self, cfg: TilesConfig, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(seed)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.router = nn.Linear(cfg.d_model, cfg.n_tiles, bias=False)
        self.norm = nn.RMSNorm(cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.router.weight, std=0.02)

    def routes(self, ctx: torch.Tensor) -> torch.Tensor:
        """Top-visit tile ids per position [B, T, visits]; the router reads only the shared embedding."""
        return self.router(ctx).topk(min(self.cfg.visits, self.cfg.n_tiles), dim=-1).indices

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied output head; 1/sqrt(d) keeps initial logits O(1)."""
        return self.norm(h) @ self.emb.weight.T * self.cfg.d_model ** -0.5

    def loss(self, logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Next-byte cross entropy."""
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))


def batch_grid(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position (sequence index, position) of a [B, T] batch, flattened row-major: ([B*T], [B*T])."""
    b, t = tokens.shape
    seq = torch.arange(b, device=tokens.device).repeat_interleave(t)
    return seq, torch.arange(t, device=tokens.device).repeat(b)
