"""One exact training step with a bounded resident set: stream tiles for the forward pass, then update each visited tile."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import build, load, save_model
from .delta_pheromone import DeltaPheromoneConfig, DeltaPheromoneField
from .episodic import EpisodicConfig, EpisodicMemoryBank
from .infer import DOC_END, extract_flower_ids, generate_fast, greedy, post_doc_end_mask_flat, predict, sum_tiles, visit_gates, visit_positions
from .model import Core, TilesConfig, batch_grid
from .pager import ResidentCache, adam_step, fresh_state, muon_step, tile_parameters
from .pheromone import PheromoneConfig, PheromoneField


class TiledModel:
    """A core plus tiles held by a resident cache; `step` never holds more than the cache's capacity of tiles."""

    def __init__(self, cfg: TilesConfig, core: Core, cache: ResidentCache, lr: float = 1e-3, weight_decay: float = 0.01,
                 router_balance: float = 0.02, pheromone: PheromoneField | None = None, jepa_weight: float = 0.0,
                 detach_write: bool = False, delta_pheromone: DeltaPheromoneField | None = None,
                 delta_contrastive: float = 0.0, quantized_adam: bool = False, core_lr_scale: float = 1.0,
                 grad_clip: float = 0.0, target_loss_weight: float = 1.0, wave_boost: float = 0.0,
                 cautious_diff_adam: bool = False, stale_diff_adam: bool = False,
                 episodic_mem: EpisodicMemoryBank | None = None, tile_opt: str = "adam") -> None:
        self.cfg, self.core, self.cache = cfg, core, cache
        self.lr, self.weight_decay, self.router_balance = lr, weight_decay, router_balance
        self.pheromone, self.delta_pheromone = pheromone, delta_pheromone
        self.episodic_mem = episodic_mem
        self.delta_contrastive, self.jepa_weight, self.detach_write = delta_contrastive, jepa_weight, detach_write
        self.quantized_adam = quantized_adam
        self.core_lr_scale = core_lr_scale
        self.grad_clip = grad_clip
        self.target_loss_weight = target_loss_weight
        self.wave_boost = wave_boost
        self.cautious_diff_adam = cautious_diff_adam
        self.stale_diff_adam = stale_diff_adam
        self.tile_opt = tile_opt
        self._step_counter: int = 0
        self.frozen_tiles: set[int] = set()
        self.specialist_step_hook = None
        self.core_adam = fresh_state()
        r_names = [n for n, _ in core.router_parameters()]
        names = ["emb", *r_names, "norm"]
        if cfg.diff_write:
            names += ["write_proj", "write_gate_w", "write_gate_b"]
        if cfg.delta_rank > 0:
            names += ["w_pq", "w_pk", "w_pv", "w_po", "w_beta_w", "w_beta_b"]
        self.core_adam["names"] = names

    def _tile_inputs(self, ctx: torch.Tensor, index: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor) -> tuple:
        flat = ctx.reshape(-1, ctx.size(-1))
        return flat[index], flat, seq[index], pos[index], seq, ctx.size(1)

    def reset_fast_state(self, batch_size: int = 1) -> None:
        """Reset transient per-stream pheromone / associative matrices / episodic context banks."""
        if self.pheromone is not None:
            self.pheromone.reset(batch_size)
        if self.delta_pheromone is not None:
            self.delta_pheromone.reset(batch_size)
        if self.episodic_mem is not None:
            self.episodic_mem.reset(batch_size)

    def _forward_and_salience(self, tokens: torch.Tensor, ctx: torch.Tensor,
                              token_weights: torch.Tensor | None = None) -> tuple:
        """Phase A: stream waves without autograd graphs and compute token salience + losses."""
        n_waves = self.cfg.waves
        bank = self.cfg.n_tiles // n_waves
        scale = self.cfg.residual_scale
        states, routes_list, gates_list, deltas = [], [], [], []
        u = ctx.detach()
        for w in range(n_waves):
            states.append(u)
            vel_w = (states[w] - states[w - 1]) if ((self.cfg.wave_velocity or self.cfg.diff_route_vel) and w >= 1) else None
            bias = self.pheromone.route_affinity(u) if self.pheromone is not None else None
            rw, gw = self.core.route_gates(u, route_bias=bias, wave=w, velocity=vel_w if self.cfg.diff_route_vel else None)
            routes_list.append(rw)
            gates_list.append(gw.detach() if gw is not None else None)
            dw = sum_tiles(self, u, tokens, routes=rw, gates=gates_list[-1], wave=w,
                           velocity=vel_w if self.cfg.wave_velocity else None)
            deltas.append(dw)
            if w < n_waves - 1:
                u = u + scale * dw.view_as(u)
        total_delta = (scale * sum(deltas)).detach().requires_grad_(True)
        logits = self.core.logits((ctx.reshape(-1, ctx.size(-1)) + total_delta).reshape(*tokens.shape, -1))
        loss = self.core.loss(logits, tokens, self.target_loss_weight, token_weights=token_weights)
        with torch.no_grad():
            tok_ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none")
            surprisal = torch.zeros(tokens.size(0), tokens.size(1), device=tokens.device)
            surprisal[:, :-1] = tok_ce.view(tokens.size(0), tokens.size(1) - 1)
            def _z(t: torch.Tensor) -> torch.Tensor:
                return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
            emb_dist = (ctx.detach() - ctx.detach().mean(dim=1, keepdim=True)).norm(dim=-1)
            r_in0 = F.rms_norm(ctx.detach(), (ctx.size(-1),)) if self.cfg.pre_norm else ctx.detach()
            top2 = self.core.raw_router_logits(r_in0).topk(min(2, self.cfg.n_tiles), dim=-1).values
            pos_sal = (_z(surprisal) + _z(emb_dist) + _z(top2[..., 0] - top2[..., -1])).reshape(-1)
        g_boost: dict[int, torch.Tensor] = {}
        g_ortho: dict[int, torch.Tensor] = {}
        if self.wave_boost > 0.0 and n_waves > 1:
            d = ctx.size(-1)
            norm_w = self.core.norm.weight.detach()
            emb_w = self.core.emb.weight.detach()
            for w in range(n_waves - 1):
                leaf = states[w + 1].detach().requires_grad_(True)
                h_norm = F.rms_norm(leaf, (d,)) * norm_w
                inter_logits = (h_norm @ emb_w.T) * (d ** -0.5)
                inter_loss = F.cross_entropy(
                    inter_logits[:, :-1].reshape(-1, inter_logits.size(-1)),
                    tokens[:, 1:].reshape(-1),
                )
                g_boost[w] = torch.autograd.grad((self.wave_boost / (n_waves - 1)) * inter_loss, leaf)[0].reshape(-1, d)
            for w in range(1, n_waves):
                prev_dw = deltas[w - 1].detach()
                dw_leaf = deltas[w].detach().requires_grad_(True)
                cos = F.cosine_similarity(dw_leaf, prev_dw, dim=-1)
                ortho_loss = (0.05 * self.wave_boost) * F.relu(cos).pow(2).mean()
                g_ortho[w] = torch.autograd.grad(ortho_loss, dw_leaf)[0]
        balance_loss = torch.zeros((), device=tokens.device)
        wave_counts: list[torch.Tensor] = []
        tok_load_weight: torch.Tensor | None = None
        if self.cfg.diff_route_vel and self.cfg.aux_free_balance:
            with torch.no_grad():
                tok_load_weight = 2.0 - (surprisal / (surprisal.mean() + 1e-6)).clamp(0.0, 1.5)
                tok_load_weight = tok_load_weight / (tok_load_weight.mean() + 1e-6)
        for w in range(n_waves):
            local_rw = routes_list[w] - w * bank
            if tok_load_weight is not None:
                w_flat = tok_load_weight.unsqueeze(-1).expand_as(local_rw).reshape(-1)
                counts = torch.bincount(local_rw.reshape(-1), weights=w_flat, minlength=bank).float() / local_rw[..., 0].numel()
            else:
                counts = torch.bincount(local_rw.reshape(-1), minlength=bank).float() / local_rw[..., 0].numel()
            wave_counts.append(counts)
            if not self.cfg.aux_free_balance and self.router_balance > 0.0:
                src = ctx if (w == 0 and not self.cfg.pre_norm and n_waves == 1) else states[w]
                vel_b = (states[w] - states[w - 1]) if (self.cfg.diff_route_vel and w >= 1) else None
                probs_w = F.softmax(self.core.route_logits(src, wave=w, velocity=vel_b).reshape(-1, bank), dim=-1).mean(dim=0)
                balance_loss = balance_loss + self.router_balance * bank * (probs_w * counts).sum()
        total = loss + balance_loss
        jepa_val = 0.0
        if self.jepa_weight > 0.0 and self.pheromone is not None and float(self.pheromone.field.abs().sum()) > 0.0:
            r_jepa = F.rms_norm(ctx, (ctx.size(-1),)) if self.cfg.pre_norm else ctx
            seq_probs = F.softmax(self.core.raw_router_logits(r_jepa), dim=-1).mean(dim=1)
            p_field = self.pheromone._ensure_batch(tokens.size(0), ctx.device).detach()
            pred_lat = torch.bmm(seq_probs.unsqueeze(1), p_field).squeeze(1)
            target_lat = (ctx + total_delta.view_as(ctx)).mean(dim=1).detach()
            var_floor = F.relu(0.1 - pred_lat.std(dim=0, unbiased=False)).mean() if tokens.size(0) > 1 else torch.zeros((), device=ctx.device)
            jepa_loss = F.mse_loss(F.normalize(pred_lat, dim=-1), F.normalize(target_lat, dim=-1)) + var_floor
            total = total + self.jepa_weight * jepa_loss
            jepa_val = float(jepa_loss.detach())
        return states, routes_list, gates_list, total_delta, loss, balance_loss, total, jepa_val, pos_sal, wave_counts, g_boost, g_ortho

    def _backward_waves(self, tokens: torch.Tensor, states: list[torch.Tensor], routes_list: list[torch.Tensor],
                        gates_list: list[torch.Tensor | None], g_top: torch.Tensor, core_grads: list[torch.Tensor],
                        pos_sal: torch.Tensor, diff_active: bool, delta_active: bool,
                        g_boost: dict[int, torch.Tensor] | None = None,
                        g_ortho: dict[int, torch.Tensor] | None = None) -> tuple:
        """Phase B: unified reverse-wave VJP across tiles, router gates, pheromones, and fast-weight matrices."""
        seq, pos = batch_grid(tokens)
        scale = self.cfg.residual_scale
        g_u = g_top.clone()
        visited_total = 0
        p_grad = torch.zeros_like(self.pheromone.field) if diff_active and self.pheromone is not None else None
        s_grad = torch.zeros_like(self.delta_pheromone.S) if delta_active and self.delta_pheromone is not None else None
        g_wpq = torch.zeros_like(self.core.w_pq.weight) if delta_active and self.core.w_pq is not None else None
        g_wpo = torch.zeros_like(self.core.w_po.weight) if delta_active and self.core.w_po is not None else None
        post_doc_flat = post_doc_end_mask_flat(tokens) if (delta_active and self.delta_pheromone is not None and self.delta_pheromone.cfg.reset_on_doc_end) else None
        staged_deposits, staged_delta, staged_delta_sal = [], [], []
        pending_vel_sub: torch.Tensor | None = None
        for w in reversed(range(self.cfg.waves)):
            if g_boost is not None and w in g_boost:
                g_u = g_u + g_boost[w]
            g_delta_w = (g_u + g_ortho[w] / scale) if (g_ortho is not None and w in g_ortho) else g_u
            rw, gw, u_w = routes_list[w], gates_list[w], states[w]
            tiles_w = torch.unique(rw).tolist()
            visited_total += len(tiles_w)
            wave_in_grad = torch.zeros_like(g_u)
            use_vel_tile = self.cfg.wave_velocity and w >= 1
            use_vel_route = self.cfg.diff_route_vel and self.cfg.diff_route and w >= 1
            use_vel = use_vel_tile or use_vel_route
            vel_3d = (states[w] - states[w - 1]) if use_vel else None
            vel_flat = vel_3d.reshape(-1, u_w.size(-1)) if (use_vel_tile and vel_3d is not None) else None
            wave_vel_grad = torch.zeros_like(g_u) if use_vel else None
            d_gw_flat = torch.zeros(rw.size(0) * rw.size(1), rw.size(2), device=tokens.device, dtype=u_w.dtype) if gw is not None else None
            for tile in tiles_w:
                index, g_tile = visit_gates(rw, gw, tile)
                x, flat, s, p, all_seq, width = self._tile_inputs(u_w, index, seq, pos)
                resident = self.cache.get(tile)
                x = x.detach().requires_grad_()
                flat = flat.detach().requires_grad_()
                vel_in = vel_flat[index].detach().requires_grad_() if vel_flat is not None else None
                p_raw = self.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if self.pheromone is not None else None
                use_p = diff_active and p_raw is not None
                p_in = p_raw.detach().requires_grad_() if use_p else (p_raw.detach() if p_raw is not None else None)
                s_leaf = self.delta_pheromone.tile_matrix(tile, x.device, tokens.size(0)).detach().requires_grad_() if delta_active and self.delta_pheromone is not None else None
                d_mem = (s_leaf, self.core.w_pq, self.core.w_po) if (delta_active and s_leaf is not None and self.core.w_pq is not None and self.core.w_po is not None) else None
                ep_ctx = self.episodic_mem.wave_context(w, x.device, tokens.size(0)) if self.episodic_mem is not None else None
                out, att_ctx = resident(x, flat, s, p, all_seq, width, pheromone=p_in, act_pheromone=p_in,
                                        delta_mem=d_mem, return_attended=True, velocity=vel_in, episodic=ep_ctx)
                grad_out = scale * (g_delta_w[index] * g_tile if g_tile is not None else g_delta_w[index])
                is_frozen = tile in self.frozen_tiles
                t_params = [] if is_frozen else list(tile_parameters(resident))
                extras = (
                    ([s_leaf, self.core.w_pq.weight, self.core.w_po.weight] if d_mem is not None else [])
                    + ([p_in] if use_p else [])
                    + ([vel_in] if vel_in is not None else [])
                )
                all_g = torch.autograd.grad(out, (*t_params, x, flat, *extras), grad_outputs=grad_out, allow_unused=True)
                n_tp = len(t_params)
                gradients = [g if g is not None else torch.zeros_like(tp) for g, tp in zip(all_g[:n_tp], t_params)]
                g_x, g_ctx = all_g[n_tp], all_g[n_tp + 1]
                cur = n_tp + 2
                if d_mem is not None:
                    g_s, g_q, g_o = all_g[cur : cur + 3]
                    cur += 3
                    if s_grad is not None and g_s is not None:
                        if g_s.size(0) == s_grad.size(0):
                            s_grad[:, tile] += g_s
                        elif s_grad.size(0) == 1:
                            s_grad[0, tile] += g_s.sum(dim=0)
                    if g_wpq is not None and g_q is not None:
                        g_wpq += g_q
                    if g_wpo is not None and g_o is not None:
                        g_wpo += g_o
                    keep_p = post_doc_flat[index] if post_doc_flat is not None else None
                    if keep_p is None:
                        staged_delta.append((tile, att_ctx.detach(), out.detach(), s))
                        staged_delta_sal.append(pos_sal[index])
                    elif keep_p.any():
                        staged_delta.append((tile, att_ctx[keep_p].detach(), out[keep_p].detach(), s[keep_p]))
                        staged_delta_sal.append(pos_sal[index[keep_p]])
                if use_p:
                    g_p = all_g[cur]
                    cur += 1
                    if p_grad is not None and g_p is not None:
                        if g_p.dim() == 2 and g_p.size(0) == p_grad.size(0):
                            p_grad[:, tile] += g_p
                        elif p_grad.size(0) == 1:
                            p_grad[0, tile] += g_p.sum(dim=0) if g_p.dim() == 2 else g_p
                if vel_in is not None:
                    g_v = all_g[cur]
                    if wave_vel_grad is not None and g_v is not None:
                        wave_vel_grad.index_add_(0, index, g_v)
                if d_gw_flat is not None:
                    g_sc = (scale * g_delta_w[index] * out.detach()).sum(dim=-1, keepdim=True)
                    d_gw_flat.index_add_(0, index, g_sc * (rw == tile).reshape(-1, rw.size(2))[index].to(u_w.dtype))
                if not is_frozen:
                    if self.tile_opt in ("muon", "muon8"):
                        muon_step(t_params, gradients, self.cache.adam[tile], self.lr, self.weight_decay,
                                  quantized=(self.quantized_adam or self.tile_opt == "muon8"),
                                  max_grad_norm=self.grad_clip)
                    else:
                        adam_step(t_params, gradients, self.cache.adam[tile], self.lr, self.weight_decay,
                                  quantized=self.quantized_adam, max_grad_norm=self.grad_clip,
                                  cautious_diff=self.cautious_diff_adam, stale_diff=self.stale_diff_adam,
                                  global_step=self._step_counter)
                    self.cache.mark_dirty(tile)
                if self.pheromone is not None:
                    staged_deposits.append((tile, out.detach(), s, pos_sal[index], -pos_sal[index]))
                wave_in_grad.index_add_(0, index, g_x)
                wave_in_grad += g_ctx
            if d_gw_flat is not None and self.cfg.diff_route:
                self._accumulate_route_gate_vjp(
                    tokens, u_w, rw, w, d_gw_flat, core_grads, wave_in_grad, diff_active, p_grad,
                    velocity=vel_3d if use_vel_route else None, wave_vel_grad=wave_vel_grad if use_vel_route else None,
                )
            g_u = g_u + wave_in_grad
            if wave_vel_grad is not None:
                g_u = g_u + wave_vel_grad
            if pending_vel_sub is not None:
                g_u = g_u - pending_vel_sub
            pending_vel_sub = wave_vel_grad
        return g_u, visited_total, p_grad, s_grad, g_wpq, g_wpo, staged_deposits, staged_delta, staged_delta_sal

    def _accumulate_route_gate_vjp(self, tokens: torch.Tensor, u_w: torch.Tensor, rw: torch.Tensor, wave: int,
                                   d_gw_flat: torch.Tensor, core_grads: list[torch.Tensor], wave_in_grad: torch.Tensor,
                                   diff_active: bool, p_grad: torch.Tensor | None,
                                   velocity: torch.Tensor | None = None,
                                   wave_vel_grad: torch.Tensor | None = None) -> None:
        """Propagate gate adjoints through `route_gates` (and live `route_affinity` when pheromones are active)."""
        u_leaf = u_w.detach().requires_grad_()
        vel_leaf = velocity.detach().requires_grad_() if (self.cfg.diff_route_vel and velocity is not None) else None
        p_route_leaf = None
        if self.pheromone is None:
            bias_live = None
        elif diff_active and self.pheromone.cfg.route_bias != 0.0:
            p_route_leaf = self.pheromone._ensure_batch(tokens.size(0), u_leaf.device).detach().requires_grad_()
            bias_live = torch.bmm(u_leaf, p_route_leaf.transpose(1, 2)) * (self.pheromone.cfg.route_bias * (u_leaf.size(-1) ** -0.5))
        else:
            bias_live = self.pheromone.route_affinity(u_leaf)
        _, gw_live = self.core.route_gates(u_leaf, route_bias=bias_live, wave=wave, fixed_routes=rw, velocity=vel_leaf)
        if gw_live is None:
            return
        r_params = [p for _, p in self.core.router_parameters()]
        nr = len(r_params)
        targets = (
            *r_params,
            u_leaf,
            *([p_route_leaf] if p_route_leaf is not None else []),
            *([vel_leaf] if vel_leaf is not None else []),
        )
        grads = torch.autograd.grad(gw_live, targets, grad_outputs=d_gw_flat.view_as(gw_live), allow_unused=True)
        for i in range(nr):
            if grads[i] is not None:
                core_grads[1 + i] = core_grads[1 + i] + grads[i]
        if grads[nr] is not None:
            wave_in_grad.add_(grads[nr].reshape_as(wave_in_grad))
        cur = nr + 1
        if p_route_leaf is not None:
            if p_grad is not None and grads[cur] is not None:
                if grads[cur].size(0) == p_grad.size(0):
                    p_grad.add_(grads[cur])
                elif p_grad.size(0) == 1:
                    p_grad[0].add_(grads[cur].sum(dim=0))
            cur += 1
        if vel_leaf is not None and wave_vel_grad is not None and grads[cur] is not None:
            wave_vel_grad.add_(grads[cur].reshape_as(wave_vel_grad))

    def _finish_core_and_fast_weights(self, tokens: torch.Tensor, ctx: torch.Tensor, total_delta: torch.Tensor,
                                      g_top: torch.Tensor, g_u: torch.Tensor, core_params: list[torch.Tensor],
                                      core_grads: list[torch.Tensor], wave_counts: list[torch.Tensor], diff_active: bool,
                                      delta_active: bool, p_grad: torch.Tensor | None, s_grad: torch.Tensor | None,
                                      g_wpq: torch.Tensor | None, g_wpo: torch.Tensor | None,
                                      staged_deposits: list, staged_delta: list, staged_delta_sal: list,
                                      states: list[torch.Tensor] | None = None,
                                      pos_sal: torch.Tensor | None = None) -> tuple[float, float, float]:
        """Compute cross-window write grads, apply Core AdamW step, adjust dynamic routing bias, and update fast fields."""
        write_grad_norm = 0.0
        if diff_active and self.pheromone is not None and self.core.write_proj is not None and self.core.write_gate is not None:
            w_params = [self.core.write_proj.weight, self.core.write_gate.weight, self.core.write_gate.bias]
            if self.pheromone.field.requires_grad and p_grad is not None and float(p_grad.abs().sum()) > 0.0:
                fields_live, grads_live = [self.pheromone.field], [p_grad]
                if self.pheromone.neg_field.requires_grad:
                    fields_live.append(self.pheromone.neg_field)
                    grads_live.append(-self.pheromone.cfg.neg_weight * p_grad)
                w_raw = torch.autograd.grad(fields_live, w_params, grad_outputs=grads_live, allow_unused=True)
                w_grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(w_raw, w_params)]
                write_grad_norm = float(sum(g.pow(2).sum() for g in w_grads).sqrt())
            else:
                w_grads = [torch.zeros_like(p) for p in w_params]
            core_params, core_grads = [*core_params, *w_params], [*core_grads, *w_grads]
        delta_write_grad_norm, contrastive_val = 0.0, 0.0
        if delta_active and self.delta_pheromone is not None and self.core.w_pk is not None and self.core.w_pv is not None and self.core.w_beta is not None:
            dw_params = [self.core.w_pk.weight, self.core.w_pv.weight, self.core.w_beta.weight, self.core.w_beta.bias]
            has_s_grad = bool(self.delta_pheromone.S.requires_grad and s_grad is not None and float(s_grad.abs().sum()) > 0.0)
            if (self.delta_contrastive > 0.0 and self.delta_pheromone.S.requires_grad and tokens.size(0) > 1
                    and self.delta_pheromone.S.size(0) == tokens.size(0) and float(self.delta_pheromone.S.detach().abs().sum()) > 0.0):
                s_live = self.delta_pheromone.S
                q_pooled = F.normalize(self.core.w_pq(ctx.detach().mean(dim=1)), dim=-1)
                m_true = torch.bmm(s_live.mean(dim=1), q_pooled.unsqueeze(-1)).squeeze(-1)
                m_fake = torch.bmm(torch.roll(s_live, shifts=1, dims=0).mean(dim=1), q_pooled.unsqueeze(-1)).squeeze(-1)
                target_dir = F.normalize(self.core.w_pv(total_delta.detach().view_as(ctx).mean(dim=1)), dim=-1).detach()
                c_loss = self.delta_contrastive * F.relu(
                    0.20 - (F.cosine_similarity(m_true, target_dir, dim=-1) - F.cosine_similarity(m_fake, target_dir, dim=-1))
                ).mean()
                contrastive_val = float(c_loss.detach())
                c_grads = torch.autograd.grad(c_loss, (self.core.w_pq.weight, *dw_params), retain_graph=has_s_grad, allow_unused=True)
                if g_wpq is not None and c_grads[0] is not None:
                    g_wpq = g_wpq + c_grads[0]
                c_dw = [g if g is not None else torch.zeros_like(p) for g, p in zip(c_grads[1:], dw_params)]
            else:
                c_dw = [torch.zeros_like(p) for p in dw_params]
            if has_s_grad:
                dw_raw = torch.autograd.grad(self.delta_pheromone.S, dw_params, grad_outputs=s_grad, allow_unused=True)
                dw_grads = [(g if g is not None else torch.zeros_like(p)) + cg for g, p, cg in zip(dw_raw, dw_params, c_dw)]
            else:
                dw_grads = c_dw
            delta_write_grad_norm = float(sum(g.pow(2).sum() for g in dw_grads).sqrt())
            core_params = [*core_params, self.core.w_pq.weight, self.core.w_pk.weight, self.core.w_pv.weight,
                           self.core.w_po.weight, self.core.w_beta.weight, self.core.w_beta.bias]
            core_grads = [*core_grads, g_wpq, dw_grads[0], dw_grads[1], g_wpo, dw_grads[2], dw_grads[3]]
        emb_total = core_grads[0] + torch.zeros_like(self.core.emb.weight).index_add(0, tokens.reshape(-1), g_u - g_top)
        core_lr = self.lr * self.core_lr_scale
        if core_lr > 0.0:
            adam_step(core_params, [emb_total, *core_grads[1:]], self.core_adam, core_lr, self.weight_decay,
                      quantized=self.quantized_adam, max_grad_norm=self.grad_clip,
                      cautious_diff=self.cautious_diff_adam, stale_diff=self.stale_diff_adam,
                      global_step=self._step_counter)
        if self.cfg.aux_free_balance and self.core.router_bias is not None and self.cfg.bias_lr > 0.0:
            bank = self.cfg.n_tiles // self.cfg.waves
            target_share = min(self.cfg.visits, bank) / float(bank)
            with torch.no_grad():
                for w, counts in enumerate(wave_counts):
                    wb = self.core.router_bias[w * bank : (w + 1) * bank]
                    wb.add_(self.cfg.bias_lr * torch.sign(target_share - counts))
                    wb.sub_(wb.mean())
                    wb.clamp_(-0.5, 0.5)
        if self.specialist_step_hook is not None:
            self.specialist_step_hook(self, core_grads)
        if delta_active and self.delta_pheromone is not None and self.core.w_pk is not None and self.core.w_pv is not None and self.core.w_beta is not None:
            flower_ids = extract_flower_ids(tokens, self.delta_pheromone.n_regions, fallback=self.delta_pheromone.active_flower)
            self.delta_pheromone.update_out_of_place(
                staged_delta, self.core.w_pk, self.core.w_pv, self.core.w_beta,
                detach=self.detach_write, salience_list=staged_delta_sal,
                flower_ids=flower_ids, doc_end_mask=(tokens == DOC_END).any(dim=1),
            )
        if self.pheromone is not None:
            self.pheromone.update_after_step(
                staged_deposits, diff_active, self.core.write_proj, self.core.write_gate,
                self.detach_write, self.cfg.d_model, bool((tokens == DOC_END).all()), tokens.size(0),
            )
        if self.episodic_mem is not None and states is not None and pos_sal is not None:
            self.episodic_mem.update(states, pos_sal.view(tokens.size(0), tokens.size(1)), tokens)
        return write_grad_norm, delta_write_grad_norm, contrastive_val

    def step(self, tokens: torch.Tensor, surprise_threshold_bpb: float = 0.0,
             token_weights: torch.Tensor | None = None) -> dict:
        """One next-byte step on a [B, T] batch across `cfg.waves` disjoint waves; only the cache is resident."""
        if getattr(self, "patcher", None) is not None or getattr(self, "deliberation", None) is not None:
            from .hierarchy import hierarchical_step
            return hierarchical_step(self, tokens, surprise_threshold_bpb=surprise_threshold_bpb)
        ctx = self.core.emb(tokens)
        states, routes_list, gates_list, total_delta, loss, balance_loss, total, jepa_val, pos_sal, wave_counts, g_boost, g_ortho = self._forward_and_salience(tokens, ctx, token_weights=token_weights)
        bpb = float(loss.detach()) / 0.6931471805599453
        if surprise_threshold_bpb > 0.0 and bpb < surprise_threshold_bpb:
            return {"loss": float(loss.detach()), "bpb": bpb, "skipped": True, "visited": 0, "peak_resident": self.cache.peak_resident}
        self._step_counter += 1
        self.core_adam["global_step"] = self._step_counter
        r_params = [p for _, p in self.core.router_parameters()]
        nr = len(r_params)
        core_params = [self.core.emb.weight, *r_params, self.core.norm.weight]
        g_top, *cg_raw = torch.autograd.grad(total, (total_delta, *core_params), allow_unused=True)
        core_grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(cg_raw, core_params)]
        diff_active = self.cfg.diff_write and self.pheromone is not None and self.core.write_proj is not None
        delta_active = self.cfg.delta_rank > 0 and self.delta_pheromone is not None and self.core.w_pq is not None
        g_u, visited_total, p_grad, s_grad, g_wpq, g_wpo, staged_dep, staged_del, staged_sal = self._backward_waves(
            tokens, states, routes_list, gates_list, g_top, core_grads, pos_sal, diff_active, delta_active,
            g_boost=g_boost, g_ortho=g_ortho,
        )
        router_grad_norm = float(sum(g.pow(2).sum() for g in core_grads[1 : 1 + nr]).sqrt().detach())
        w_gn, dw_gn, c_val = self._finish_core_and_fast_weights(
            tokens, ctx, total_delta, g_top, g_u, core_params, core_grads, wave_counts,
            diff_active, delta_active, p_grad, s_grad, g_wpq, g_wpo, staged_dep, staged_del, staged_sal,
            states=states, pos_sal=pos_sal,
        )
        return {
            "loss": float(loss.detach()), "balance": float(balance_loss.detach()), "jepa": jepa_val,
            "router_grad_norm": router_grad_norm, "write_grad_norm": w_gn, "delta_write_grad_norm": dw_gn,
            "delta_contrastive": c_val, "visited": visited_total, "peak_resident": self.cache.peak_resident,
        }

    def save(self, root: Path) -> None:
        """Flushes resident tiles and writes core parameters, optimizer state and config."""
        save_model(self, root)

    def close(self) -> None:
        """Writes changed tiles back and releases every resident tile."""
        for index in list(self.cache.tiles):
            self.cache.evict(index)
