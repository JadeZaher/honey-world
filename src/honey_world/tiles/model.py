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
    n_heads: int = 1
    alibi: bool = False
    waves: int = 1
    pre_norm: bool = False
    residual_scale: float = 1.0
    diff_write: bool = False
    chunk_size: int = 0
    max_active_tiles: int = 0
    delta_rank: int = 0
    diff_route: bool = False
    aux_free_balance: bool = False
    bias_lr: float = 1e-3
    product_key_routing: bool = False
    pk_dim: int = 64
    sliding_window: int = 0
    hybrid_linear_ratio: int = 0
    attn_out_proj: bool = False
    qk_norm: bool = False
    pos_mode: str = ""
    diff_attn: bool = False
    wave_velocity: bool = False
    diff_route_vel: bool = False
    episodic_slots: int = 0
    slab_bits: int = 0


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, n_rope_heads: int) -> torch.Tensor:
    """Apply Rotary Position Embeddings to the first `n_rope_heads` of `x` [nh, L, dh]; leave remaining heads unrotated (NoPE)."""
    if n_rope_heads <= 0:
        return x
    dh = x.size(-1)
    inv_freq = 10000.0 ** (-torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh)
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [L, dh // 2]
    cos = angles.cos().to(x.dtype).unsqueeze(0)  # [1, L, dh // 2]
    sin = angles.sin().to(x.dtype).unsqueeze(0)  # [1, L, dh // 2]
    x_rot = x[:n_rope_heads]
    x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
    rotated = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)
    if n_rope_heads == x.size(0):
        return rotated
    return torch.cat([rotated, x[n_rope_heads:]], dim=0)


class Tile(nn.Module):
    """Self-contained block: multi-head (optional ALiBi/sliding-window/linear) attention over context rows, then a gated FFN."""

    def __init__(self, cfg: TilesConfig, seed: int, tile_index: int = 0) -> None:
        super().__init__()
        d = cfg.d_model
        if d % cfg.n_heads != 0:
            raise ValueError(f"d_model ({d}) must be divisible by n_heads ({cfg.n_heads})")
        if cfg.n_tiles % cfg.waves != 0:
            raise ValueError(f"n_tiles ({cfg.n_tiles}) must be divisible by waves ({cfg.waves})")
        self.seed = seed
        self.tile_index = tile_index
        self.n_heads = cfg.n_heads
        self.alibi = cfg.alibi
        self.qk_norm = cfg.qk_norm
        self.pos_mode = cfg.pos_mode
        self.diff_attn = cfg.diff_attn
        self.wave_velocity = cfg.wave_velocity
        effective_pos_mode = self.pos_mode or ("alibi" if self.alibi else "none")
        if effective_pos_mode in ("rope", "hybrid_rope_nope") and (d // cfg.n_heads) % 2 != 0:
            raise ValueError(f"head dim ({d // cfg.n_heads}) must be even for pos_mode={effective_pos_mode!r}")
        if self.diff_attn and (d // cfg.n_heads) % 2 != 0:
            raise ValueError(f"head dim ({d // cfg.n_heads}) must be even for diff_attn=True")
        self.pre_norm = cfg.pre_norm
        self.sliding_window = cfg.sliding_window
        self.use_linear_attn = cfg.hybrid_linear_ratio > 0 and (tile_index % (cfg.hybrid_linear_ratio + 1)) != cfg.hybrid_linear_ratio
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.o: nn.Linear | None = nn.Linear(d, d, bias=False) if cfg.attn_out_proj else None
        self.diff_lambda: nn.Parameter | None = nn.Parameter(torch.zeros(cfg.n_heads)) if cfg.diff_attn else None
        self.vel_gain: nn.Parameter | None = nn.Parameter(torch.tensor(0.5)) if cfg.wave_velocity else None
        self.norm = nn.RMSNorm(d)
        self.w_gate, self.w_up = (nn.Linear(d, d * cfg.ffn_mult, bias=False) for _ in range(2))
        self.w_down = nn.Linear(d * cfg.ffn_mult, d, bias=False)
        self.reset()

    def reset(self) -> None:
        """Initialises from the tile's own seed, so a tile is identical whether built fresh or paged in."""
        torch.manual_seed(self.seed)
        for layer in (self.q, self.k, self.v, self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(layer.weight, std=0.02)
        if self.o is not None:
            nn.init.normal_(self.o.weight, std=0.02)
        with torch.no_grad():
            self.norm.weight.fill_(1.0)
            if self.diff_lambda is not None:
                self.diff_lambda.fill_(-0.4)
            if self.vel_gain is not None:
                self.vel_gain.fill_(0.5)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor, ctx_seq: torch.Tensor, width: int,
                pheromone: torch.Tensor | None = None, act_pheromone: torch.Tensor | None = None,
                delta_mem: tuple[torch.Tensor, nn.Linear, nn.Linear] | None = None,
                return_attended: bool = False,
                velocity: torch.Tensor | None = None,
                episodic: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`x` [n, D] inputs of visited positions; `ctx` [B*T, D] all context rows; `seq`/`pos` of each
        visited position; `ctx_seq` of each context row and `width` rows per sequence. A position attends
        only to rows of its own sequence at or before it (O(n*T) memory, linear in batch size B).
        Optional `pheromone` [D] is prepended as a virtual stigmergic context token."""
        d = x.size(-1)
        nh = self.n_heads
        dh = d // nh
        b = ctx.size(0) // width
        ctx_3d = ctx.view(b, width, d)  # [B, T, D]
        x_in = F.rms_norm(x, (d,)) if self.pre_norm else x
        ctx_in = F.rms_norm(ctx_3d, (d,)) if self.pre_norm else ctx_3d
        k_all = self.k(ctx_in)          # [B, T, D]
        v_all = self.v(ctx_in)          # [B, T, D]
        if self.vel_gain is not None and velocity is not None:
            vel_in = F.rms_norm(velocity, (d,)) if self.pre_norm else velocity
            x_q = x_in + torch.tanh(self.vel_gain) * vel_in
        else:
            x_q = x_in
        q_x = self.q(x_q)               # [n, D]
        t_idx = torch.arange(width, device=x.device).unsqueeze(0)  # [1, T]
        effective_pos_mode = self.pos_mode or ("alibi" if self.alibi else "none")
        slopes = (
            (2.0 ** (-8.0 * torch.arange(1, nh + 1, device=x.device, dtype=x.dtype) / nh)).view(nh, 1, 1)
            if effective_pos_mode == "alibi"
            else None
        )
        n_rope_heads = nh if effective_pos_mode == "rope" else (nh // 2 if effective_pos_mode == "hybrid_rope_nope" else 0)
        k_pos = torch.arange(width, device=x.device) if n_rope_heads > 0 else None
        k_p_all = self.k(pheromone) if pheromone is not None else None
        v_p_all = self.v(pheromone) if pheromone is not None else None
        ep_in = (F.rms_norm(episodic[0], (d,)) if self.pre_norm else episodic[0]) if episodic is not None else None
        k_ep_all = self.k(ep_in) if ep_in is not None else None
        v_ep_all = self.v(ep_in) if ep_in is not None else None
        v_ep_mask = episodic[1] if episodic is not None else None
        chunks = []
        order = []
        for bi in range(b):
            mask = seq == bi
            if not mask.any():
                continue
            idx_b = mask.nonzero(as_tuple=True)[0]
            nb = idx_b.numel()
            q_b = q_x[idx_b].view(nb, nh, dh).transpose(0, 1)             # [nh, n_b, dh]
            k_b = k_all[bi].view(width, nh, dh).transpose(0, 1)           # [nh, T, dh]
            v_b = v_all[bi].view(width, nh, dh).transpose(0, 1)           # [nh, T, dh]
            pos_b = pos[idx_b]                                            # [n_b]
            if self.use_linear_attn:
                # O(T * dh^2) causal linear attention (QK-norm + ELU+1 feature map) for hybrid 3:1 long-context stability
                phi_k = F.elu(F.rms_norm(k_b, (dh,))) + 1.0               # [nh, T, dh]
                phi_q = F.elu(F.rms_norm(q_b, (dh,))) + 1.0               # [nh, n_b, dh]
                kv_cum = torch.cumsum(phi_k.unsqueeze(-1) * v_b.unsqueeze(-2), dim=1)  # [nh, T, dh, dh]
                k_cum = torch.cumsum(phi_k, dim=1)                        # [nh, T, dh]
                kv_sel = kv_cum[:, pos_b]                                 # [nh, n_b, dh, dh]
                k_sel = k_cum[:, pos_b]                                   # [nh, n_b, dh]
                num = torch.einsum("hnd,hnde->hne", phi_q, kv_sel)
                den = torch.einsum("hnd,hnd->hn", phi_q, k_sel).unsqueeze(-1).clamp(min=1e-6)
                out_b = (num / den).transpose(0, 1).reshape(nb, d)
            else:
                if self.qk_norm:
                    q_b = F.rms_norm(q_b, (dh,))
                    k_b = F.rms_norm(k_b, (dh,))
                if n_rope_heads > 0 and k_pos is not None:
                    q_b = _apply_rope(q_b, pos_b, n_rope_heads)
                    k_b = _apply_rope(k_b, k_pos, n_rope_heads)
                pos_col = pos_b.unsqueeze(1)                                  # [n_b, 1]
                mask_causal = t_idx > pos_col
                if self.sliding_window > 0:
                    mask_causal = mask_causal | ((pos_col - t_idx) >= self.sliding_window)
                alibi_bias = (slopes * (pos_col - t_idx).clamp(min=0).unsqueeze(0)) if slopes is not None else None
                if self.diff_attn and self.diff_lambda is not None:
                    dh2 = dh // 2
                    scale_d = dh2 ** -0.5
                    q1, q2 = q_b.chunk(2, dim=-1)
                    k1, k2 = k_b.chunk(2, dim=-1)
                    s1 = torch.bmm(q1, k1.transpose(1, 2)) * scale_d
                    s2 = torch.bmm(q2, k2.transpose(1, 2)) * scale_d
                    if alibi_bias is not None:
                        s1 = s1 - alibi_bias
                        s2 = s2 - alibi_bias
                    s1 = s1.masked_fill(mask_causal.unsqueeze(0), float("-inf"))
                    s2 = s2.masked_fill(mask_causal.unsqueeze(0), float("-inf"))
                    if k_p_all is not None and v_p_all is not None:
                        kp_raw = k_p_all[bi : bi + 1] if k_p_all.dim() == 2 else k_p_all.view(1, d)
                        vp_raw = v_p_all[bi : bi + 1] if v_p_all.dim() == 2 else v_p_all.view(1, d)
                        k_p = kp_raw.view(1, nh, dh).transpose(0, 1)
                        v_p = vp_raw.view(1, nh, dh).transpose(0, 1)
                        kp1, kp2 = k_p.chunk(2, dim=-1)
                        p_s1 = torch.bmm(q1, kp1.transpose(1, 2)) * scale_d
                        p_s2 = torch.bmm(q2, kp2.transpose(1, 2)) * scale_d
                        s1 = torch.cat([p_s1, s1], dim=-1)
                        s2 = torch.cat([p_s2, s2], dim=-1)
                        v_b = torch.cat([v_p, v_b], dim=1)
                    if k_ep_all is not None and v_ep_all is not None and v_ep_mask is not None:
                        m_len = k_ep_all.size(1)
                        k_eb = k_ep_all[bi].view(m_len, nh, dh).transpose(0, 1)
                        v_eb = v_ep_all[bi].view(m_len, nh, dh).transpose(0, 1)
                        if self.qk_norm:
                            k_eb = F.rms_norm(k_eb, (dh,))
                        ke1, ke2 = k_eb.chunk(2, dim=-1)
                        es1 = torch.bmm(q1, ke1.transpose(1, 2)) * scale_d
                        es2 = torch.bmm(q2, ke2.transpose(1, 2)) * scale_d
                        bad_ep = (~v_ep_mask[bi]).view(1, 1, m_len)
                        es1 = es1.masked_fill(bad_ep, float("-inf"))
                        es2 = es2.masked_fill(bad_ep, float("-inf"))
                        s1 = torch.cat([es1, s1], dim=-1)
                        s2 = torch.cat([es2, s2], dim=-1)
                        v_b = torch.cat([v_eb, v_b], dim=1)
                    lam = torch.sigmoid(self.diff_lambda).view(nh, 1, 1)
                    attn = s1.softmax(dim=-1) - lam * s2.softmax(dim=-1)
                    head_out = F.rms_norm(torch.bmm(attn, v_b), (dh,)) * (1.0 - 0.4)
                    out_b = head_out.transpose(0, 1).reshape(nb, d)
                else:
                    scores = torch.bmm(q_b, k_b.transpose(1, 2)) * (dh ** -0.5)   # [nh, n_b, T]
                    if alibi_bias is not None:
                        scores = scores - alibi_bias
                    scores = scores.masked_fill(mask_causal.unsqueeze(0), float("-inf"))
                    if k_p_all is not None and v_p_all is not None:
                        kp_raw = k_p_all[bi : bi + 1] if k_p_all.dim() == 2 else k_p_all.view(1, d)
                        vp_raw = v_p_all[bi : bi + 1] if v_p_all.dim() == 2 else v_p_all.view(1, d)
                        k_p = kp_raw.view(1, nh, dh).transpose(0, 1)              # [nh, 1, dh]
                        v_p = vp_raw.view(1, nh, dh).transpose(0, 1)              # [nh, 1, dh]
                        p_score = torch.bmm(q_b, k_p.transpose(1, 2)) * (dh ** -0.5)  # [nh, n_b, 1]
                        scores = torch.cat([p_score, scores], dim=-1)             # [nh, n_b, T+1]
                        v_b = torch.cat([v_p, v_b], dim=1)                        # [nh, T+1, dh]
                    if k_ep_all is not None and v_ep_all is not None and v_ep_mask is not None:
                        m_len = k_ep_all.size(1)
                        k_eb = k_ep_all[bi].view(m_len, nh, dh).transpose(0, 1)   # [nh, M, dh]
                        v_eb = v_ep_all[bi].view(m_len, nh, dh).transpose(0, 1)   # [nh, M, dh]
                        if self.qk_norm:
                            k_eb = F.rms_norm(k_eb, (dh,))
                        ep_score = torch.bmm(q_b, k_eb.transpose(1, 2)) * (dh ** -0.5)  # 0 ALiBi distance penalty
                        ep_score = ep_score.masked_fill((~v_ep_mask[bi]).view(1, 1, m_len), float("-inf"))
                        scores = torch.cat([ep_score, scores], dim=-1)            # [nh, n_b, M+T(+1)]
                        v_b = torch.cat([v_eb, v_b], dim=1)
                    out_b = torch.bmm(scores.softmax(dim=-1), v_b).transpose(0, 1).reshape(nb, d)
            chunks.append(out_b)
            order.append(idx_b)
        attended = torch.empty_like(x)
        if chunks:
            attended[torch.cat(order)] = torch.cat(chunks, dim=0)
        att_ctx = attended
        if delta_mem is not None:
            s_tile, w_pq, w_po = delta_mem
            q_mem = F.normalize(w_pq(attended), dim=-1)
            m_mem = torch.bmm(s_tile[seq], q_mem.unsqueeze(-1)).squeeze(-1)
            attended = attended + w_po(m_mem)
        if self.o is not None:
            attended = self.o(attended)
        h = self.norm(x + attended)
        gate = self.w_gate(h)
        if act_pheromone is not None:
            # Activation-shaping pheromone modulates the FFN gate per visited token (bounded tanh gain)
            ap = act_pheromone[seq] if act_pheromone.dim() == 2 else act_pheromone.view(1, d)
            gain = torch.tanh(ap.mean(dim=-1, keepdim=True)) * 0.5
            gate = gate * (1.0 + gain)
        out = attended + self.w_down(F.silu(gate) * self.w_up(h))
        return (out, att_ctx) if return_attended else out


class Core(nn.Module):
    """Always-resident parameters: byte embedding, router, final norm and tied output head."""

    def __init__(self, cfg: TilesConfig, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(seed)
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.router = None if cfg.product_key_routing else nn.Linear(cfg.d_model, cfg.n_tiles, bias=False)
        self.norm = nn.RMSNorm(cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.product_key_routing:
            import math
            self.pk_side = int(math.ceil(math.sqrt(cfg.n_tiles)))
            self.pk_q1 = nn.Linear(cfg.d_model, cfg.pk_dim, bias=False)
            self.pk_q2 = nn.Linear(cfg.d_model, cfg.pk_dim, bias=False)
            self.pk_k1 = nn.Linear(cfg.pk_dim, self.pk_side, bias=False)
            self.pk_k2 = nn.Linear(cfg.pk_dim, self.pk_side, bias=False)
            for layer in (self.pk_q1, self.pk_q2, self.pk_k1, self.pk_k2):
                nn.init.normal_(layer.weight, std=0.02)
        else:
            assert self.router is not None
            nn.init.normal_(self.router.weight, std=0.02)
            self.pk_side = 0
            self.pk_q1 = self.pk_q2 = self.pk_k1 = self.pk_k2 = None
        self.spec_proj: nn.Linear | None = None
        self.base_n_tiles: int = cfg.n_tiles
        self.freeze_base_router: bool = False
        if cfg.aux_free_balance:
            self.register_buffer("router_bias", torch.zeros(cfg.n_tiles))
        else:
            self.router_bias = None
        if cfg.diff_write:
            self.write_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.write_gate = nn.Linear(cfg.d_model, 1, bias=True)
            nn.init.zeros_(self.write_proj.weight)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.zeros_(self.write_gate.bias)
        else:
            self.write_proj = None
            self.write_gate = None
        if cfg.delta_rank > 0:
            r = cfg.delta_rank
            self.w_pq = nn.Linear(cfg.d_model, r, bias=False)
            self.w_pk = nn.Linear(cfg.d_model, r, bias=False)
            self.w_pv = nn.Linear(cfg.d_model, r, bias=False)
            self.w_po = nn.Linear(r, cfg.d_model, bias=False)
            self.w_beta = nn.Linear(cfg.d_model, 1, bias=True)
            for layer in (self.w_pq, self.w_pk, self.w_pv):
                nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(self.w_po.weight)
            nn.init.zeros_(self.w_beta.weight)
            nn.init.zeros_(self.w_beta.bias)
        else:
            self.w_pq = self.w_pk = self.w_pv = self.w_po = self.w_beta = None

    def router_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Named trainable router parameters (Product-Key, dense linear, and/or mounted specialist router)."""
        if self.spec_proj is not None and self.freeze_base_router:
            return [("spec_proj", self.spec_proj.weight)]
        if self.cfg.product_key_routing and self.pk_q1 is not None:
            base = [
                ("pk_q1", self.pk_q1.weight),
                ("pk_q2", self.pk_q2.weight),
                ("pk_k1", self.pk_k1.weight),
                ("pk_k2", self.pk_k2.weight),
            ]
        else:
            assert self.router is not None
            base = [("router", self.router.weight)]
        if self.spec_proj is not None:
            base.append(("spec_proj", self.spec_proj.weight))
        return base

    def _base_router_logits(self, r_in: torch.Tensor, n_base: int) -> torch.Tensor:
        if self.cfg.product_key_routing and self.pk_q1 is not None:
            s1 = self.pk_k1(self.pk_q1(r_in))
            s2 = self.pk_k2(self.pk_q2(r_in))
            side = s1.size(-1)
            grid = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).reshape(*r_in.shape[:-1], side * side)
            return grid[..., :n_base]
        assert self.router is not None
        return self.router(r_in)[..., :n_base]

    def factored_pk_topk(self, r_in: torch.Tensor, k: int, m: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(sqrt(K)) factored top-m Product-Key search (Carbon Thesis §8.3.1 / V9-S2).

        Selects the top-m sub-keys from s1 and s2 independently so only an m x m candidate grid
        is materialized instead of the full S x S = O(K) outer sum.
        """
        assert self.cfg.product_key_routing and self.pk_q1 is not None and self.pk_q2 is not None
        assert self.pk_k1 is not None and self.pk_k2 is not None
        s1 = self.pk_k1(self.pk_q1(r_in))  # [..., side]
        s2 = self.pk_k2(self.pk_q2(r_in))  # [..., side]
        side = s1.size(-1)
        m_use = min(side, max(k, 8) if m is None else max(k, int(m)))
        # Ensure m_use^2 covers valid tile ids when n_tiles is close to side^2.
        v1, i1 = s1.topk(m_use, dim=-1)  # [..., m]
        v2, i2 = s2.topk(m_use, dim=-1)  # [..., m]
        cand_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(*r_in.shape[:-1], m_use * m_use)
        cand_ids = (i1.unsqueeze(-1) * side + i2.unsqueeze(-2)).reshape(*r_in.shape[:-1], m_use * m_use)
        if self.cfg.n_tiles < side * side:
            cand_scores = cand_scores.masked_fill(cand_ids >= self.cfg.n_tiles, float("-inf"))
        top_v, top_pos = cand_scores.topk(k, dim=-1)
        top_ids = cand_ids.gather(-1, top_pos)
        return top_v, top_ids

    def raw_router_logits(self, r_in: torch.Tensor) -> torch.Tensor:
        """Compute full [B, T, n_tiles] routing scores (interleaving mounted specialist tiles per wave bank)."""
        if self.spec_proj is None:
            return self._base_router_logits(r_in, self.cfg.n_tiles)
        b_log = self._base_router_logits(r_in, self.base_n_tiles)
        s_log = self.spec_proj(r_in)
        waves = self.cfg.waves
        b_bank = self.base_n_tiles // waves
        s_bank = s_log.size(-1) // waves
        parts = []
        for w in range(waves):
            parts.append(b_log[..., w * b_bank : (w + 1) * b_bank])
            parts.append(s_log[..., w * s_bank : (w + 1) * s_bank])
        return torch.cat(parts, dim=-1)

    def route_logits(self, ctx: torch.Tensor, route_bias: torch.Tensor | None = None, wave: int = 0,
                     velocity: torch.Tensor | None = None) -> torch.Tensor:
        """Causal router logits [B, T, bank] within disjoint `wave` bank (chunk-pooled from chunk c-1 when chunk_size > 0)."""
        bank = self.cfg.n_tiles // self.cfg.waves
        start, end = wave * bank, (wave + 1) * bank
        ctx_r = (ctx + 0.5 * velocity) if (self.cfg.diff_route_vel and velocity is not None) else ctx
        r_in = F.rms_norm(ctx_r, (ctx_r.size(-1),)) if self.cfg.pre_norm else ctx_r
        logits = self.raw_router_logits(r_in)[..., start:end]
        if route_bias is not None:
            logits = logits + route_bias[..., start:end]
        if self.cfg.chunk_size > 0:
            b, t, _ = logits.shape
            cs = self.cfg.chunk_size
            n_chunks = (t + cs - 1) // cs
            chunk_logits = []
            for ci in range(n_chunks):
                c_vec = logits[:, :1, :] if ci == 0 else logits[:, (ci - 1) * cs : ci * cs, :].mean(dim=1, keepdim=True)
                chunk_logits.append(c_vec.expand(b, min(cs, t - ci * cs), bank))
            logits = torch.cat(chunk_logits, dim=1)
        return logits

    def route_gates(self, ctx: torch.Tensor, route_bias: torch.Tensor | None = None, wave: int = 0,
                    cap_active: bool = True, fixed_routes: torch.Tensor | None = None,
                    velocity: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Select Top-K tiles (with DeepSeek-V3 dynamic bias when enabled) and return (routes, unbiased_gates)."""
        bank = self.cfg.n_tiles // self.cfg.waves
        start, end = wave * bank, (wave + 1) * bank
        k_vis = min(self.cfg.visits, bank)
        logits = self.route_logits(ctx, route_bias=route_bias, wave=wave, velocity=velocity)
        if fixed_routes is None:
            with torch.no_grad():
                sel = torch.sigmoid(logits.detach()) if (self.cfg.diff_route or self.cfg.aux_free_balance) else logits.detach()
                if self.cfg.aux_free_balance and self.router_bias is not None:
                    sel = sel + self.router_bias[start:end]
                if cap_active and 0 < self.cfg.max_active_tiles < bank:
                    m = max(self.cfg.max_active_tiles, k_vis)
                    probs = sel if (self.cfg.diff_route or self.cfg.aux_free_balance) else F.softmax(sel, dim=-1)
                    active = probs.sum(dim=(0, 1)).topk(m).indices
                    mask = torch.full((bank,), float("-inf"), device=sel.device, dtype=sel.dtype)
                    mask[active] = 0.0
                    sel = sel + mask
                local_idx = sel.topk(k_vis, dim=-1).indices
                routes = local_idx + start
        else:
            routes = fixed_routes
            local_idx = routes - start
        if not self.cfg.diff_route:
            return routes, None
        aff = torch.sigmoid(logits).gather(-1, local_idx)
        gates = k_vis * (aff / (aff.sum(dim=-1, keepdim=True) + 1e-8))
        return routes, gates

    def routes(self, ctx: torch.Tensor, route_bias: torch.Tensor | None = None, wave: int = 0,
               cap_active: bool = True, velocity: torch.Tensor | None = None) -> torch.Tensor:
        """Top-visit tile ids per position [B, T, visits] within disjoint `wave` bank."""
        return self.route_gates(ctx, route_bias=route_bias, wave=wave, cap_active=cap_active, velocity=velocity)[0]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied output head; 1/sqrt(d) keeps initial logits O(1)."""
        return self.norm(h) @ self.emb.weight.T * self.cfg.d_model ** -0.5

    def loss(self, logits: torch.Tensor, tokens: torch.Tensor, target_loss_weight: float = 1.0,
             token_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Next-byte cross entropy, with optional span up-weighting or signed per-token RLVR weights."""
        if token_weights is not None:
            b, t = tokens.shape
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none").view(b, t - 1)
            tw = token_weights.to(device=ce.device, dtype=ce.dtype)
            return (ce * tw).sum() / tw.abs().sum().clamp(min=1.0)
        if target_loss_weight == 1.0:
            return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        b, t = tokens.shape
        targets = tokens[:, 1:]
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view(b, t - 1)
        span_mask = torch.zeros((b, t - 1), dtype=torch.bool)
        tok_rows = tokens.detach().cpu().tolist()
        for bi, row in enumerate(tok_rows):
            in_ans = False
            for j in range(t - 1):
                if not in_ans and row[j] == 32 and j >= 2 and row[j - 1] == 58:
                    if row[j - 2] == 65:  # "A: "
                        in_ans = True
                    elif j >= 4 and row[j - 4] == 65 and row[j - 3] == 78 and row[j - 2] == 83:  # "ANS: "
                        in_ans = True
                    elif j >= 6 and row[j - 6 : j - 1] == [84, 114, 97, 99, 101]:  # "Trace: "
                        in_ans = True
                if in_ans:
                    span_mask[bi, j] = True
                    if row[j + 1] == 10:  # '\n'
                        in_ans = False
        w = torch.where(span_mask.to(logits.device), ce.new_tensor(float(target_loss_weight)), ce.new_tensor(1.0))
        return (ce * w).sum() / w.sum().clamp(min=1.0)


def batch_grid(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position (sequence index, position) of a [B, T] batch, flattened row-major: ([B*T], [B*T])."""
    b, t = tokens.shape
    seq = torch.arange(b, device=tokens.device).repeat_interleave(t)
    return seq, torch.arange(t, device=tokens.device).repeat(b)
