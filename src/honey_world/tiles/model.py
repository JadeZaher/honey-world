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

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor, ctx_seq: torch.Tensor, width: int,
                pheromone: torch.Tensor | None = None, act_pheromone: torch.Tensor | None = None) -> torch.Tensor:
        """`x` [n, D] inputs of visited positions; `ctx` [B*T, D] all context rows; `seq`/`pos` of each
        visited position; `ctx_seq` of each context row and `width` rows per sequence. A position attends
        only to rows of its own sequence at or before it (O(n*T) memory, linear in batch size B).
        Optional `pheromone` [D] is prepended as a virtual stigmergic context token."""
        d = x.size(-1)
        b = ctx.size(0) // width
        ctx_3d = ctx.view(b, width, d)  # [B, T, D]
        k_all = self.k(ctx_3d)          # [B, T, D]
        v_all = self.v(ctx_3d)          # [B, T, D]
        q_x = self.q(x)                 # [n, D]
        t_idx = torch.arange(width, device=x.device).unsqueeze(0)  # [1, T]
        k_p_all = self.k(pheromone) if pheromone is not None else None
        v_p_all = self.v(pheromone) if pheromone is not None else None
        chunks = []
        order = []
        for bi in range(b):
            mask = seq == bi
            if not mask.any():
                continue
            idx_b = mask.nonzero(as_tuple=True)[0]
            q_b = q_x[idx_b]                                       # [n_b, D]
            scores = (q_b @ k_all[bi].T) * (d ** -0.5)             # [n_b, T]
            scores = scores.masked_fill(t_idx > pos[idx_b].unsqueeze(1), float("-inf"))
            v_b = v_all[bi]                                        # [T, D]
            if k_p_all is not None and v_p_all is not None:
                k_p = k_p_all[bi : bi + 1] if k_p_all.dim() == 2 else k_p_all.view(1, d)
                v_p = v_p_all[bi : bi + 1] if v_p_all.dim() == 2 else v_p_all.view(1, d)
                p_score = (q_b @ k_p.T) * (d ** -0.5)              # [n_b, 1]
                scores = torch.cat([p_score, scores], dim=-1)      # [n_b, T+1]
                v_b = torch.cat([v_p, v_b], dim=0)                 # [T+1, D]
            chunks.append(scores.softmax(dim=-1) @ v_b)
            order.append(idx_b)
        attended = torch.empty_like(x)
        if chunks:
            attended[torch.cat(order)] = torch.cat(chunks, dim=0)
        h = self.norm(x + attended)
        gate = self.w_gate(h)
        if act_pheromone is not None:
            # Activation-shaping pheromone modulates the FFN gate per visited token (bounded tanh gain)
            ap = act_pheromone[seq] if act_pheromone.dim() == 2 else act_pheromone.view(1, d)
            gain = torch.tanh(ap.mean(dim=-1, keepdim=True)) * 0.5
            gate = gate * (1.0 + gain)
        return attended + self.w_down(F.silu(gate) * self.w_up(h))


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

    def routes(self, ctx: torch.Tensor, route_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Top-visit tile ids per position [B, T, visits]; the router reads only the shared embedding
        plus an optional stigmergic pheromone affinity bias."""
        logits = self.router(ctx)
        if route_bias is not None:
            logits = logits + route_bias
        return logits.topk(min(self.cfg.visits, self.cfg.n_tiles), dim=-1).indices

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
