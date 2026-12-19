"""One exact training step with a bounded resident set: stream tiles for the forward pass, then update each visited tile."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .delta_pheromone import DeltaPheromoneConfig, DeltaPheromoneField
from .model import Core, TilesConfig, batch_grid
from .pager import L2PageStore, PageStore, ResidentCache, adam_step, fresh_state, tile_parameters
from .pheromone import PheromoneConfig, PheromoneField


def visit_positions(routes: torch.Tensor, tile: int) -> torch.Tensor:
    """Flattened indices of the positions that visit `tile`."""
    return (routes == tile).any(dim=-1).reshape(-1).nonzero(as_tuple=True)[0]


class TiledModel:
    """A core plus tiles held by a resident cache; `step` never holds more than the cache's capacity of tiles."""

    def __init__(self, cfg: TilesConfig, core: Core, cache: ResidentCache, lr: float = 1e-3, weight_decay: float = 0.01,
                 router_balance: float = 0.02, pheromone: PheromoneField | None = None, jepa_weight: float = 0.0,
                 detach_write: bool = False, delta_pheromone: DeltaPheromoneField | None = None,
                 delta_contrastive: float = 0.0) -> None:
        self.cfg, self.core, self.cache = cfg, core, cache
        self.lr, self.weight_decay, self.router_balance = lr, weight_decay, router_balance
        self.pheromone = pheromone
        self.delta_pheromone = delta_pheromone
        self.delta_contrastive = delta_contrastive
        self.jepa_weight = jepa_weight
        self.detach_write = detach_write
        self.core_adam = fresh_state()
        names = ["emb", "router", "norm"]
        if cfg.diff_write:
            names += ["write_proj", "write_gate_w", "write_gate_b"]
        if cfg.delta_rank > 0:
            names += ["w_pq", "w_pk", "w_pv", "w_po", "w_beta_w", "w_beta_b"]
        self.core_adam["names"] = names

    def _tile_inputs(self, ctx: torch.Tensor, index: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor) -> tuple:
        flat = ctx.reshape(-1, ctx.size(-1))
        return flat[index], flat, seq[index], pos[index], seq, ctx.size(1)

    def step(self, tokens: torch.Tensor) -> dict:
        """One next-byte step on a [B, T] batch across `cfg.waves` disjoint waves; only the cache is resident."""
        ctx = self.core.emb(tokens)
        seq, pos = batch_grid(tokens)
        n_waves = self.cfg.waves
        bank = self.cfg.n_tiles // n_waves
        scale = self.cfg.residual_scale
        states: list[torch.Tensor] = []
        routes_list: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        u = ctx.detach()
        for w in range(n_waves):
            states.append(u)
            bias = self.pheromone.route_affinity(u) if self.pheromone is not None else None
            rw = self.core.routes(u, route_bias=bias, wave=w)
            routes_list.append(rw)
            dw = sum_tiles(self, u, tokens, routes=rw, wave=w)
            deltas.append(dw)
            if w < n_waves - 1:
                u = u + scale * dw.view_as(u)
        total_delta = (scale * sum(deltas)).detach().requires_grad_(True)
        logits = self.core.logits((ctx.reshape(-1, ctx.size(-1)) + total_delta).reshape(*tokens.shape, -1))
        loss = self.core.loss(logits, tokens)
        with torch.no_grad():
            tok_ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none")
            surprisal = torch.zeros(tokens.size(0), tokens.size(1), device=tokens.device)
            surprisal[:, :-1] = tok_ce.view(tokens.size(0), tokens.size(1) - 1)
            def _z(t: torch.Tensor) -> torch.Tensor:
                return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
            emb_dist = (ctx.detach() - ctx.detach().mean(dim=1, keepdim=True)).norm(dim=-1)
            r_in0 = F.rms_norm(ctx.detach(), (ctx.size(-1),)) if self.cfg.pre_norm else ctx.detach()
            r_logits = self.core.router(r_in0)
            top2 = r_logits.topk(min(2, self.cfg.n_tiles), dim=-1).values
            route_margin = top2[..., 0] - top2[..., -1]
            pos_salience_flat = (_z(surprisal) + _z(emb_dist) + _z(route_margin)).reshape(-1)
            neg_salience_flat = (-pos_salience_flat)
        balance_loss = torch.zeros((), device=tokens.device)
        for w in range(n_waves):
            start, end = w * bank, (w + 1) * bank
            rw = routes_list[w]
            src = ctx if (w == 0 and not self.cfg.pre_norm and n_waves == 1) else (
                F.rms_norm(states[w], (ctx.size(-1),)) if self.cfg.pre_norm else states[w]
            )
            probs_w = F.softmax(self.core.router(src)[..., start:end].reshape(-1, bank), dim=-1).mean(dim=0)
            counts = torch.bincount((rw - start).reshape(-1), minlength=bank).float() / rw[..., 0].numel()
            balance_loss = balance_loss + self.router_balance * bank * (probs_w * counts).sum()
        total = loss + balance_loss
        jepa_val = 0.0
        if self.jepa_weight > 0.0 and self.pheromone is not None and float(self.pheromone.field.abs().sum()) > 0.0:
            r_jepa = F.rms_norm(ctx, (ctx.size(-1),)) if self.cfg.pre_norm else ctx
            seq_probs = F.softmax(self.core.router(r_jepa), dim=-1).mean(dim=1)  # [B, n_tiles]
            p_field = self.pheromone._ensure_batch(tokens.size(0), ctx.device).detach()  # [B, n_tiles, D]
            pred_lat = torch.bmm(seq_probs.unsqueeze(1), p_field).squeeze(1)  # [B, D]
            target_lat = (ctx + total_delta.view_as(ctx)).mean(dim=1).detach()  # [B, D]
            jepa_mse = F.mse_loss(F.normalize(pred_lat, dim=-1), F.normalize(target_lat, dim=-1))
            var_floor = F.relu(0.1 - pred_lat.std(dim=0, unbiased=False)).mean() if tokens.size(0) > 1 else torch.zeros((), device=ctx.device)
            jepa_loss = jepa_mse + var_floor
            total = total + self.jepa_weight * jepa_loss
            jepa_val = float(jepa_loss.detach())
        core_params = [self.core.emb.weight, self.core.router.weight, self.core.norm.weight]
        g_top, *core_grads = torch.autograd.grad(total, (total_delta, *core_params))
        g_u = g_top.clone()
        visited_total = 0
        diff_active = self.cfg.diff_write and self.pheromone is not None and self.core.write_proj is not None
        delta_active = self.cfg.delta_rank > 0 and self.delta_pheromone is not None and self.core.w_pq is not None
        p_grad = torch.zeros_like(self.pheromone.field) if diff_active else None
        s_grad = torch.zeros_like(self.delta_pheromone.S) if delta_active else None
        g_wpq = torch.zeros_like(self.core.w_pq.weight) if delta_active else None
        g_wpo = torch.zeros_like(self.core.w_po.weight) if delta_active else None
        staged_deposits: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        staged_delta: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        staged_delta_sal: list[torch.Tensor] = []
        for w in reversed(range(n_waves)):  # phase B: reverse-wave exact VJP through disjoint wave tile banks
            rw = routes_list[w]
            u_w = states[w]
            tiles_w = torch.unique(rw).tolist()
            visited_total += len(tiles_w)
            wave_in_grad = torch.zeros_like(g_u)
            for tile in tiles_w:
                index = visit_positions(rw, tile)
                x, flat, s, p, all_seq, width = self._tile_inputs(u_w, index, seq, pos)
                resident = self.cache.get(tile)
                x = x.detach().requires_grad_()
                flat = flat.detach().requires_grad_()
                p_vec = self.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if self.pheromone is not None else None
                if delta_active and self.delta_pheromone is not None and self.core.w_pq is not None and self.core.w_po is not None:
                    s_leaf = self.delta_pheromone.tile_matrix(tile, x.device, tokens.size(0)).detach().requires_grad_()
                    out, att_ctx = resident(
                        x, flat, s, p, all_seq, width, pheromone=p_vec, act_pheromone=p_vec,
                        delta_mem=(s_leaf, self.core.w_pq, self.core.w_po), return_attended=True,
                    )
                    *gradients, g_x, g_ctx, g_s, g_q, g_o = torch.autograd.grad(
                        out, (*tile_parameters(resident), x, flat, s_leaf, self.core.w_pq.weight, self.core.w_po.weight),
                        grad_outputs=scale * g_u[index], allow_unused=True,
                    )
                    gradients = [g if g is not None else torch.zeros_like(tp) for g, tp in zip(gradients, tile_parameters(resident))]
                    if s_grad is not None and g_s is not None and g_s.size(0) == s_grad.size(0):
                        s_grad[:, tile] += g_s
                    if g_wpq is not None and g_q is not None:
                        g_wpq += g_q
                    if g_wpo is not None and g_o is not None:
                        g_wpo += g_o
                    staged_delta.append((tile, att_ctx.detach(), out.detach(), s))
                    staged_delta_sal.append(pos_salience_flat[index])
                elif diff_active and p_vec is not None:
                    p_leaf = p_vec.detach().requires_grad_()
                    out = resident(x, flat, s, p, all_seq, width, pheromone=p_leaf, act_pheromone=p_leaf)
                    *gradients, g_x, g_ctx, g_p = torch.autograd.grad(
                        out, (*tile_parameters(resident), x, flat, p_leaf), grad_outputs=scale * g_u[index]
                    )
                    if p_grad is not None and g_p.dim() == 2 and g_p.size(0) == p_grad.size(0):
                        p_grad[:, tile] += g_p
                    elif p_grad is not None and g_p.dim() == 1:
                        p_grad[0, tile] += g_p
                else:
                    out = resident(x, flat, s, p, all_seq, width, pheromone=p_vec, act_pheromone=p_vec)
                    *gradients, g_x, g_ctx = torch.autograd.grad(out, (*tile_parameters(resident), x, flat), grad_outputs=scale * g_u[index])
                adam_step(tile_parameters(resident), gradients, self.cache.adam[tile], self.lr, self.weight_decay)
                if self.pheromone is not None:
                    if diff_active:
                        staged_deposits.append((tile, out.detach(), s, pos_salience_flat[index], neg_salience_flat[index]))
                    else:
                        self.pheromone.deposit(tile, out, seq=s, salience=pos_salience_flat[index], neg_salience=neg_salience_flat[index])
                wave_in_grad.index_add_(0, index, g_x)
                wave_in_grad += g_ctx
                self.cache.mark_dirty(tile)
            g_u = g_u + wave_in_grad
        write_grad_norm = 0.0
        if diff_active and self.core.write_proj is not None and self.core.write_gate is not None:
            w_params = [self.core.write_proj.weight, self.core.write_gate.weight, self.core.write_gate.bias]
            if self.pheromone.field.requires_grad and p_grad is not None and float(p_grad.abs().sum()) > 0.0:
                w_grads_raw = torch.autograd.grad(self.pheromone.field, w_params, grad_outputs=p_grad, allow_unused=True)
                w_grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(w_grads_raw, w_params)]
                write_grad_norm = float(sum(g.pow(2).sum() for g in w_grads).sqrt())
            else:
                w_grads = [torch.zeros_like(p) for p in w_params]
            core_params = [*core_params, *w_params]
            core_grads = [*core_grads, *w_grads]
        delta_write_grad_norm = 0.0
        contrastive_val = 0.0
        if delta_active and self.delta_pheromone is not None and self.core.w_pk is not None and self.core.w_pv is not None and self.core.w_beta is not None:
            dw_params = [self.core.w_pk.weight, self.core.w_pv.weight, self.core.w_beta.weight, self.core.w_beta.bias]
            if self.delta_contrastive > 0.0 and tokens.size(0) > 1 and float(self.delta_pheromone.S.abs().sum()) > 0.0:
                # Shuffled-stream contrastive margin: S[b] must predict stream b better than S[(b+1)%B]
                s_mean = self.delta_pheromone.S.mean(dim=1)  # [B, r, r]
                q_win = F.normalize(self.core.w_pq(ctx.detach().mean(dim=1)), dim=-1)  # [B, r]
                v_win = F.normalize(self.core.w_pv(ctx.detach().mean(dim=1)), dim=-1).detach()  # [B, r]
                m_pos = torch.bmm(s_mean, q_win.unsqueeze(-1)).squeeze(-1)  # [B, r]
                m_neg = torch.bmm(s_mean.roll(1, dims=0), q_win.unsqueeze(-1)).squeeze(-1)  # [B, r]
                c_loss = self.delta_contrastive * F.relu(
                    0.2 + F.cosine_similarity(m_neg, v_win, dim=-1) - F.cosine_similarity(m_pos, v_win, dim=-1)
                ).mean()
                contrastive_val = float(c_loss.detach())
                c_grads = torch.autograd.grad(c_loss, (self.core.w_pq.weight, *dw_params), retain_graph=True, allow_unused=True)
                if g_wpq is not None and c_grads[0] is not None:
                    g_wpq = g_wpq + c_grads[0]
                c_dw = [g if g is not None else torch.zeros_like(p) for g, p in zip(c_grads[1:], dw_params)]
            else:
                c_dw = [torch.zeros_like(p) for p in dw_params]
            if self.delta_pheromone.S.requires_grad and s_grad is not None and float(s_grad.abs().sum()) > 0.0:
                dw_raw = torch.autograd.grad(self.delta_pheromone.S, dw_params, grad_outputs=s_grad, allow_unused=True)
                dw_grads = [(g if g is not None else torch.zeros_like(p)) + cg for g, p, cg in zip(dw_raw, dw_params, c_dw)]
            else:
                dw_grads = c_dw
            delta_write_grad_norm = float(sum(g.pow(2).sum() for g in dw_grads).sqrt())
            core_params = [*core_params, self.core.w_pq.weight, self.core.w_pk.weight, self.core.w_pv.weight,
                           self.core.w_po.weight, self.core.w_beta.weight, self.core.w_beta.bias]
            core_grads = [*core_grads, g_wpq, dw_grads[0], dw_grads[1], g_wpo, dw_grads[2], dw_grads[3]]
        emb_grad = g_u - g_top
        emb_total = core_grads[0] + torch.zeros_like(self.core.emb.weight).index_add(0, tokens.reshape(-1), emb_grad)
        adam_step(core_params, [emb_total, *core_grads[1:]], self.core_adam, self.lr, self.weight_decay)
        if delta_active and self.delta_pheromone is not None and self.core.w_pk is not None and self.core.w_pv is not None and self.core.w_beta is not None:
            flower_ids = _extract_flower_ids(tokens, self.delta_pheromone.n_regions)
            self.delta_pheromone.update_out_of_place(
                staged_delta, self.core.w_pk, self.core.w_pv, self.core.w_beta,
                detach=self.detach_write, salience_list=staged_delta_sal, flower_ids=flower_ids,
            )
        if self.pheromone is not None:
            if diff_active and self.core.write_proj is not None and self.core.write_gate is not None:
                # Post-adam_step out-of-place 1-step differentiable deposit with global detach of t-2 graph
                rho = self.pheromone.cfg.decay
                base_pos = self.pheromone.field.detach() * (1.0 - rho)
                base_neg = self.pheromone.neg_field.detach() * (1.0 - rho)
                pos_delta = torch.zeros_like(base_pos)
                neg_delta = torch.zeros_like(base_neg)
                d_scale = self.cfg.d_model ** 0.5 * 0.05 * max(rho, 0.05)
                for tile, out_d, s, ps, ns in staged_deposits:
                    if out_d.numel() == 0:
                        continue
                    proj = F.normalize(out_d + self.core.write_proj(out_d), dim=-1)
                    gate = torch.sigmoid(self.core.write_gate(out_d))  # [n, 1]
                    written = proj * (gate * d_scale)
                    if self.detach_write:
                        written = written.detach()
                    for bi in range(self.pheromone.batch_size):
                        m = s == bi
                        if not m.any():
                            continue
                        w_pos = F.softmax(ps[m].float(), dim=0).unsqueeze(1)
                        w_neg = F.softmax(ns[m].float(), dim=0).unsqueeze(1)
                        pos_delta[bi, tile] = pos_delta[bi, tile] + (written[m] * w_pos).sum(dim=0)
                        neg_delta[bi, tile] = neg_delta[bi, tile] + (written[m].detach() * w_neg).sum(dim=0)
                self.pheromone.field = base_pos + pos_delta
                self.pheromone.neg_field = base_neg + neg_delta
            else:
                self.pheromone.evaporate()
        return {"loss": float(loss.detach()), "jepa_loss": jepa_val, "write_grad_norm": write_grad_norm,
                "delta_write_grad_norm": delta_write_grad_norm, "tiles": visited_total}

    def save(self, root: Path) -> None:
        """Writes every resident tile back and the core; nothing stays only in memory."""
        for index in list(self.cache.tiles):
            self.cache.evict(index)
        if self.cache.store is not None:
            self.cache.store.flush()
        root.mkdir(parents=True, exist_ok=True)
        payload = {"core": self.core.state_dict(), "adam": self.core_adam, "cfg": vars(self.cfg)}
        if self.pheromone is not None:
            payload["pheromone"] = {
                "cfg": vars(self.pheromone.cfg),
                "field": self.pheromone.field.detach().cpu(),
                "neg_field": self.pheromone.neg_field.detach().cpu(),
            }
        if self.delta_pheromone is not None:
            payload["delta_pheromone"] = {
                "cfg": vars(self.delta_pheromone.cfg),
                "S": self.delta_pheromone.S.detach().cpu(),
                "regions": self.delta_pheromone.regions.detach().cpu(),
            }
        torch.save(payload, root / "core.pt")

    def close(self) -> None:
        """Writes changed tiles back and releases every resident tile."""
        for index in list(self.cache.tiles):
            self.cache.evict(index)


def _extract_flower_ids(tokens: torch.Tensor, n_regions: int) -> torch.Tensor | None:
    """Derive per-stream flower region IDs from `[FLOWER:<tag>]` markers, falling back to `bi % n_regions`."""
    if n_regions <= 1:
        return None
    marker = b"[FLOWER:"
    ids: list[int] = []
    for bi, row in enumerate(tokens.detach().cpu().tolist()):
        raw = bytes(b for b in row if 0 <= b < 256)
        pos = raw.rfind(marker)
        if pos >= 0 and pos + len(marker) + 2 <= len(raw):
            tag = raw[pos + len(marker):pos + len(marker) + 4]
            ids.append(sum(tag) % n_regions)
        else:
            ids.append(bi % n_regions)
    return torch.tensor(ids, dtype=torch.long, device=tokens.device)


def build(cfg: TilesConfig, root: Path | None, capacity: int, seed: int = 0,
          pheromone_cfg: PheromoneConfig | None = None, jepa_weight: float = 0.0,
          pheromone_streams: int = 1, detach_write: bool = False, l2_tiles: int = 0,
          delta_cfg: DeltaPheromoneConfig | None = None, delta_contrastive: float = 0.0) -> TiledModel:
    """A model over a page store (or in memory only when `root` is None) keeping `capacity` tiles resident."""
    store = (L2PageStore(root, l2_tiles) if l2_tiles > 0 else PageStore(root)) if root else None
    field = PheromoneField(cfg.n_tiles, cfg.d_model, pheromone_cfg, batch_size=pheromone_streams) if pheromone_cfg is not None else None
    dfield = DeltaPheromoneField(cfg.n_tiles, delta_cfg, batch_size=pheromone_streams) if delta_cfg is not None else None
    return TiledModel(cfg, Core(cfg, seed), ResidentCache(cfg, store, capacity), pheromone=field,
                      jepa_weight=jepa_weight, detach_write=detach_write, delta_pheromone=dfield,
                      delta_contrastive=delta_contrastive)


def load(root: Path, capacity: int = 1 << 30, l2_tiles: int = 0) -> TiledModel:
    """Rebuilds a saved model; tiles come back from the store page by page."""
    record = torch.load(root / "core.pt", map_location="cpu", weights_only=True)
    config = TilesConfig(**{k: record["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in record["cfg"]})
    core = Core(config)
    core.load_state_dict(record["core"])
    store = L2PageStore(root, l2_tiles) if l2_tiles > 0 else PageStore(root)
    cache = ResidentCache(config, store, capacity)
    p_field = None
    if "pheromone" in record:
        pr = record["pheromone"]
        pcfg = PheromoneConfig(**{k: pr["cfg"][k] for k in PheromoneConfig.__dataclass_fields__ if k in pr["cfg"]})
        p_field = PheromoneField(config.n_tiles, config.d_model, pcfg, batch_size=pr["field"].size(0))
        p_field.field.copy_(pr["field"])
        p_field.neg_field.copy_(pr["neg_field"])
    d_field = None
    if "delta_pheromone" in record:
        dr = record["delta_pheromone"]
        dcfg = DeltaPheromoneConfig(**{k: dr["cfg"][k] for k in DeltaPheromoneConfig.__dataclass_fields__ if k in dr["cfg"]})
        d_field = DeltaPheromoneField(config.n_tiles, dcfg, batch_size=dr["S"].size(0))
        d_field.S.copy_(dr["S"])
        if "regions" in dr and dr["regions"].shape == d_field.regions.shape:
            d_field.regions.copy_(dr["regions"])
    model = TiledModel(config, core, cache, pheromone=p_field, delta_pheromone=d_field)
    model.core_adam = record["adam"]
    return model




def sum_tiles(model: TiledModel, ctx: torch.Tensor, tokens: torch.Tensor, routes: torch.Tensor | None = None,
              wave: int = 0) -> torch.Tensor:
    """Sum of visited tile outputs per position [B*T, D] within `wave`, one tile resident at a time and without gradients."""
    if routes is None:
        bias = model.pheromone.route_affinity(ctx.detach()) if model.pheromone is not None else None
        routes = model.core.routes(ctx.detach(), route_bias=bias, wave=wave, cap_active=False)
    seq, pos = batch_grid(tokens)
    tile_sum = torch.zeros_like(ctx).reshape(-1, ctx.size(-1))
    with torch.no_grad():
        for tile in torch.unique(routes).tolist():
            index = visit_positions(routes, tile)
            x, flat, s, p, all_seq, width = model._tile_inputs(ctx, index, seq, pos)
            p_vec = model.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if model.pheromone is not None else None
            d_mem = None
            if model.delta_pheromone is not None and model.core.w_pq is not None and model.core.w_po is not None:
                d_mem = (model.delta_pheromone.tile_matrix(tile, x.device, tokens.size(0)), model.core.w_pq, model.core.w_po)
            tile_sum[index] += model.cache.get(tile)(x.detach(), flat.detach(), s, p, all_seq, width,
                                                     pheromone=p_vec, act_pheromone=p_vec, delta_mem=d_mem)
    return tile_sum


@torch.no_grad()
def predict(model: TiledModel, tokens: torch.Tensor) -> torch.Tensor:
    """Next-byte logits [B, T, vocab] across `cfg.waves` disjoint waves with no update."""
    u = model.core.emb(tokens)
    scale = model.cfg.residual_scale
    for w in range(model.cfg.waves):
        delta = sum_tiles(model, u, tokens, wave=w)
        u = u + scale * delta.view_as(u)
    return model.core.logits(u)


@torch.no_grad()
def greedy(model: TiledModel, prompt: list[int], max_new: int, width: int = 256) -> list[int]:
    """Greedy continuation of a byte prompt; the window is cropped to the last `width` bytes."""
    seq = list(prompt)
    for _ in range(max_new):
        x = torch.tensor([seq[-width:]], device=model.core.emb.weight.device)
        seq.append(int(predict(model, x)[0, -1].argmax()))
    return seq[len(prompt):]
