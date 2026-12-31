"""Stage 2 + Stage 3 integration seam: wires EntropyBytePatcher & DeliberationController into TiledModel
with exact two-phase O(R)-resident reverse-recurrence and reverse-wave tile VJP."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .deliberate import DeliberationConfig, DeliberationController
from .infer import sum_tiles, visit_gates
from .model import batch_grid
from .pager import adam_step, muon_step, tile_parameters
from .patcher import EntropyBytePatcher, PatcherConfig

if TYPE_CHECKING:
    from .step import TiledModel


def attach_hierarchy(
    model: TiledModel,
    patcher_cfg: PatcherConfig | None = None,
    delib_cfg: DeliberationConfig | None = None,
    device: torch.device | None = None,
) -> None:
    """Attach optional Stage-2 `EntropyBytePatcher` and/or Stage-3 `DeliberationController` to `model`."""
    dev = device or model.core.emb.weight.device
    model.patcher = EntropyBytePatcher(patcher_cfg).to(dev) if patcher_cfg is not None else None
    model.deliberation = DeliberationController(delib_cfg).to(dev) if delib_cfg is not None else None
    if model.patcher is not None or model.deliberation is not None:
        params: list[torch.Tensor] = []
        if model.patcher is not None:
            params.extend(model.patcher.parameters())
        if model.deliberation is not None:
            params.extend(model.deliberation.parameters())
        model.hierarchy_opt = torch.optim.AdamW(params, lr=model.lr, weight_decay=model.weight_decay)


def hierarchical_predict(model: TiledModel, tokens: torch.Tensor, halt_mode: str | None = None,
                         fixed_steps: int | None = None) -> tuple[torch.Tensor, int]:
    """Run Stage-2 patched forward and/or Stage-3 Huginn/Ouro latent deliberation through paged tiles."""
    patcher: EntropyBytePatcher | None = getattr(model, "patcher", None)
    delib: DeliberationController | None = getattr(model, "deliberation", None)
    boundaries = None
    if patcher is not None:
        u0, boundaries = patcher.encode_patches(tokens)
        grid_toks = torch.zeros(tokens.size(0), u0.size(1), dtype=tokens.dtype, device=tokens.device)
    else:
        u0 = model.core.emb(tokens)
        grid_toks = tokens
    scale = model.cfg.residual_scale

    def wave_block(z_in: torch.Tensor) -> torch.Tensor:
        u = z_in
        for w in range(model.cfg.waves):
            delta = sum_tiles(model, u, grid_toks, wave=w)
            u = u + scale * delta.view_as(u)
        return u - z_in

    def readout(z_lat: torch.Tensor) -> torch.Tensor:
        if patcher is not None and boundaries is not None:
            return patcher.decode_bytes(tokens, z_lat, boundaries)
        return model.core.logits(z_lat)

    if delib is not None:
        mode = halt_mode or ("ouro" if delib.cfg.ouro_mode else "kl")
        _, logits, steps_taken = delib.rollout(
            u0, wave_block, readout, min_steps=(1 if mode == "ouro" else 2),
            fixed_steps=fixed_steps, halt_mode=mode,
        )
        return logits, steps_taken
    return readout(u0 + wave_block(u0)), 1


def _stream_waves_nograd(model: TiledModel, u_in: torch.Tensor, grid_toks: torch.Tensor) -> tuple:
    """Phase-A no-grad wave streaming for one deliberation step; returns (states, routes, gates, delta_leaf)."""
    scale = model.cfg.residual_scale
    states, routes_l, gates_l, deltas = [], [], [], []
    u = u_in.detach()
    for w in range(model.cfg.waves):
        states.append(u)
        bias = model.pheromone.route_affinity(u) if model.pheromone is not None else None
        rw, gw = model.core.route_gates(u, route_bias=bias, wave=w)
        routes_l.append(rw)
        gates_l.append(gw.detach() if gw is not None else None)
        dw = sum_tiles(model, u, grid_toks, routes=rw, gates=gates_l[-1], wave=w)
        deltas.append(dw)
        if w < model.cfg.waves - 1:
            u = u + scale * dw.view_as(u)
    d_leaf = (scale * sum(deltas)).view_as(u_in).detach().requires_grad_(True)
    return states, routes_l, gates_l, d_leaf


def _backward_step_waves(model: TiledModel, grid_toks: torch.Tensor, states: list[torch.Tensor],
                         routes_l: list[torch.Tensor], gates_l: list[torch.Tensor | None], g_delta_flat: torch.Tensor,
                         tile_grads: dict[int, list[torch.Tensor]], core_grads: list[torch.Tensor]) -> tuple[torch.Tensor, set[int]]:
    """Phase-B reverse-wave tile VJP for one deliberation step; accumulates tile & router grads inside ResidentCache."""
    seq, pos = batch_grid(grid_toks)
    scale = model.cfg.residual_scale
    g_u = g_delta_flat.clone()
    visited: set[int] = set()
    for w in reversed(range(model.cfg.waves)):
        rw, gw, u_w = routes_l[w], gates_l[w], states[w]
        wave_in_grad = torch.zeros_like(g_u)
        d_gw_flat = torch.zeros(rw.size(0) * rw.size(1), rw.size(2), device=grid_toks.device, dtype=u_w.dtype) if gw is not None else None
        for tile in torch.unique(rw).tolist():
            visited.add(int(tile))
            index, g_tile = visit_gates(rw, gw, tile)
            x, flat, s, p, all_seq, width = model._tile_inputs(u_w, index, seq, pos)
            resident = model.cache.get(tile)
            x = x.detach().requires_grad_()
            flat = flat.detach().requires_grad_()
            p_vec = model.pheromone.tile_context(tile, x.device, batch_size=grid_toks.size(0)) if model.pheromone is not None else None
            p_in = p_vec.detach() if p_vec is not None else None
            ep_ctx = model.episodic_mem.wave_context(w, x.device, grid_toks.size(0)) if model.episodic_mem is not None else None
            d_mem = (model.delta_pheromone.tile_matrix(tile, x.device, grid_toks.size(0)).detach(), model.core.w_pq, model.core.w_po) if (
                model.cfg.delta_rank > 0 and model.delta_pheromone is not None and model.core.w_pq is not None and model.core.w_po is not None
            ) else None
            out = resident(x, flat, s, p, all_seq, width, pheromone=p_in, act_pheromone=p_in, delta_mem=d_mem, episodic=ep_ctx)
            grad_out = scale * (g_u[index] * g_tile if g_tile is not None else g_u[index])
            is_frozen = tile in model.frozen_tiles
            t_params = [] if is_frozen else list(tile_parameters(resident))
            all_g = torch.autograd.grad(out, (*t_params, x, flat), grad_outputs=grad_out, allow_unused=True)
            n_tp = len(t_params)
            if not is_frozen:
                g_cur = [ (g if g is not None else torch.zeros_like(tp)).detach().cpu() for g, tp in zip(all_g[:n_tp], t_params) ]
                if tile in tile_grads:
                    tile_grads[tile] = [a + b for a, b in zip(tile_grads[tile], g_cur)]
                else:
                    tile_grads[tile] = g_cur
            g_x, g_ctx = all_g[n_tp], all_g[n_tp + 1]
            if d_gw_flat is not None:
                g_sc = (scale * g_u[index] * out.detach()).sum(dim=-1, keepdim=True)
                d_gw_flat.index_add_(0, index, g_sc * (rw == tile).reshape(-1, rw.size(2))[index].to(u_w.dtype))
            wave_in_grad.index_add_(0, index, g_x)
            wave_in_grad += g_ctx
        if d_gw_flat is not None and model.cfg.diff_route:
            model._accumulate_route_gate_vjp(grid_toks, u_w, rw, w, d_gw_flat, core_grads, wave_in_grad, False, None)
        g_u = g_u + wave_in_grad
    return g_u - g_delta_flat, visited


def _add_param_grads(params: list[torch.Tensor], grads: tuple[torch.Tensor | None, ...]) -> None:
    for p, g in zip(params, grads):
        if g is not None:
            p.grad = g.detach() if p.grad is None else (p.grad + g.detach())


def hierarchical_step(model: TiledModel, tokens: torch.Tensor, aux_weight: float = 0.2,
                      surprise_threshold_bpb: float = 0.0) -> dict:
    """Two-phase O(R)-resident training step updating Patcher, Deliberation, Core, and every visited Tile."""
    patcher: EntropyBytePatcher | None = getattr(model, "patcher", None)
    delib: DeliberationController | None = getattr(model, "deliberation", None)
    opt: torch.optim.Optimizer | None = getattr(model, "hierarchy_opt", None)
    if opt is not None:
        for pg in opt.param_groups:
            pg["lr"] = model.lr
        opt.zero_grad(set_to_none=True)

    boundaries = None
    aux_loss = torch.zeros((), device=tokens.device)
    compression_ratio = 1.0
    eff_aux_weight = aux_weight
    hnet_active = bool(patcher is not None and patcher.cfg.hnet_mode)
    if patcher is not None:
        boundaries = patcher.patch_boundaries(tokens)
        x_emb = patcher.emb(tokens)
        u0, _ = patcher.encode_from_embeddings(x_emb, boundaries)
        if hnet_active:
            eff_aux_weight = 1.0
        else:
            aux_loss = patcher.aux_entropy_loss(tokens)
        grid_toks = torch.zeros(tokens.size(0), u0.size(1), dtype=tokens.dtype, device=tokens.device)
    else:
        u0 = model.core.emb(tokens)
        grid_toks = tokens

    u0_leaf = u0.detach().requires_grad_(True)
    ouro_active = bool(delib is not None and delib.cfg.ouro_mode)
    steps_taken = delib.cfg.max_steps if ouro_active else (delib.sample_train_depth() if delib is not None else 1)
    records = []
    z_cur = u0_leaf
    for _ in range(steps_taken):
        z_in = z_cur.detach().requires_grad_(True)
        inj = delib.step_norm(z_in + delib.anchor_proj(u0_leaf)) if delib is not None else z_in
        ws, wr, wg, d_leaf = _stream_waves_nograd(model, inj, grid_toks)
        inj_leaf = inj.detach().requires_grad_(True)
        z_out = (z_in + delib.gate_delta(inj_leaf, d_leaf)) if delib is not None else (z_in + d_leaf)
        records.append((z_in, inj, inj_leaf, ws, wr, wg, d_leaf, z_out))
        z_cur = z_out

    def _readout(z_lat: torch.Tensor) -> torch.Tensor:
        if patcher is not None and boundaries is not None:
            return patcher.decode_bytes(tokens, z_lat, boundaries)
        return model.core.logits(z_lat)

    r_params = [p for _, p in model.core.router_parameters()]
    core_params = [model.core.emb.weight, *r_params, model.core.norm.weight]
    core_grads = [torch.zeros_like(p) for p in core_params]
    mean_depth = float(steps_taken)
    g_z_steps: list[torch.Tensor] | None = None
    g_z: torch.Tensor

    if ouro_active and delib is not None:
        z_leaves = [rec[-1].detach().requires_grad_(True) for rec in records]
        step_logits = [_readout(zl) for zl in z_leaves]
        q = delib.ouro_exit_probs(z_leaves)
        ouro_total, expected_ce, mean_depth = delib.ouro_loss(
            step_logits, q, tokens, target_loss_weight=getattr(model, "target_loss_weight", 1.0),
        )
        ce_loss = expected_ce
        bpb = float(ce_loss) / math.log(2.0)
        if surprise_threshold_bpb > 0.0 and bpb < surprise_threshold_bpb:
            return {"loss": float(ce_loss), "bpb": bpb, "skipped": True, "visited": 0,
                    "delib_steps": steps_taken, "mean_depth": mean_depth,
                    "patch_count": u0.size(1) if patcher is not None else tokens.size(1),
                    "peak_resident": model.cache.peak_resident}
        top_total = ouro_total + eff_aux_weight * aux_loss
        exit_params = [delib.exit_head.weight, delib.exit_head.bias]
        if patcher is not None:
            p_params = list(patcher.parameters())
            all_top_g = torch.autograd.grad(top_total, (*z_leaves, *p_params, *exit_params), allow_unused=True)
            g_z_steps = [g if g is not None else torch.zeros_like(zl) for g, zl in zip(all_top_g[:steps_taken], z_leaves)]
            _add_param_grads(p_params, all_top_g[steps_taken : steps_taken + len(p_params)])
            _add_param_grads(exit_params, all_top_g[steps_taken + len(p_params) :])
        else:
            ro_params = [model.core.emb.weight, model.core.norm.weight]
            all_top_g = torch.autograd.grad(top_total, (*z_leaves, *ro_params, *exit_params), allow_unused=True)
            g_z_steps = [g if g is not None else torch.zeros_like(zl) for g, zl in zip(all_top_g[:steps_taken], z_leaves)]
            if all_top_g[steps_taken] is not None:
                core_grads[0] = core_grads[0] + all_top_g[steps_taken]
            if all_top_g[steps_taken + 1] is not None:
                core_grads[-1] = core_grads[-1] + all_top_g[steps_taken + 1]
            _add_param_grads(exit_params, all_top_g[steps_taken + 2 :])
        g_z = g_z_steps[-1]
    else:
        z_fin = records[-1][-1].detach().requires_grad_(True)
        p_dec = None
        if hnet_active and patcher is not None and boundaries is not None:
            logits, p_dec = patcher.decode_bytes_with_probs(tokens, z_fin, boundaries)
            if p_dec is not None:
                aux_loss, compression_ratio = patcher.ratio_loss(p_dec, boundaries)
        else:
            logits = _readout(z_fin)
        ce_loss = model.core.loss(logits, tokens, getattr(model, "target_loss_weight", 1.0))
        bpb = float(ce_loss.detach()) / math.log(2.0)
        if surprise_threshold_bpb > 0.0 and bpb < surprise_threshold_bpb:
            return {"loss": float(ce_loss.detach()), "bpb": bpb, "skipped": True, "visited": 0,
                    "delib_steps": steps_taken, "mean_depth": mean_depth,
                    "patch_count": u0.size(1) if patcher is not None else tokens.size(1),
                    "peak_resident": model.cache.peak_resident}
        top_total = ce_loss + eff_aux_weight * aux_loss
        if patcher is not None:
            p_params = list(patcher.parameters())
            g_z, *gp = torch.autograd.grad(top_total, (z_fin, *p_params), allow_unused=True)
            _add_param_grads(p_params, tuple(gp))
        else:
            g_z, g_emb, g_norm = torch.autograd.grad(top_total, (z_fin, model.core.emb.weight, model.core.norm.weight), allow_unused=True)
            if g_emb is not None:
                core_grads[0] = core_grads[0] + g_emb
            if g_norm is not None:
                core_grads[-1] = core_grads[-1] + g_norm

    tile_grads: dict[int, list[torch.Tensor]] = {}
    visited_all: set[int] = set()
    g_u0_acc = torch.zeros_like(u0_leaf)
    for t_idx in reversed(range(steps_taken)):
        z_in, inj, inj_leaf, ws, wr, wg, d_leaf, z_out = records[t_idx]
        if g_z_steps is not None:
            g_z = g_z_steps[t_idx] if t_idx == steps_taken - 1 else (g_z + g_z_steps[t_idx])
        d_gate = [delib.step_gate.weight] if delib is not None else []
        gz_in1, g_inj_dir, g_d, *gg = torch.autograd.grad(z_out, (z_in, inj_leaf, d_leaf, *d_gate), grad_outputs=g_z, allow_unused=True)
        if delib is not None:
            _add_param_grads(d_gate, tuple(gg))
        g_inj_wave, vis = _backward_step_waves(model, grid_toks, ws, wr, wg, g_d.reshape(-1, g_d.size(-1)), tile_grads, core_grads)
        visited_all |= vis
        g_inj_tot = (g_inj_dir if g_inj_dir is not None else torch.zeros_like(inj_leaf)) + g_inj_wave.view_as(inj_leaf)
        if delib is not None:
            d_in = [delib.step_norm.weight, delib.anchor_proj.weight]
            gz_in2, gu0_s, *gi = torch.autograd.grad(inj, (z_in, u0_leaf, *d_in), grad_outputs=g_inj_tot, allow_unused=True)
            _add_param_grads(d_in, tuple(gi))
            if gu0_s is not None:
                g_u0_acc = g_u0_acc + gu0_s
            g_z = (gz_in1 if gz_in1 is not None else torch.zeros_like(z_in)) + (gz_in2 if gz_in2 is not None else torch.zeros_like(z_in))
        else:
            g_z = (gz_in1 if gz_in1 is not None else torch.zeros_like(z_in)) + g_inj_tot
    g_u0_acc = g_u0_acc + g_z

    if patcher is not None:
        p_params = list(patcher.parameters())
        gp_enc = torch.autograd.grad(u0, p_params, grad_outputs=g_u0_acc, allow_unused=True)
        _add_param_grads(p_params, gp_enc)
    else:
        ge_enc = torch.autograd.grad(u0, (model.core.emb.weight,), grad_outputs=g_u0_acc, allow_unused=True)[0]
        if ge_enc is not None:
            core_grads[0] = core_grads[0] + ge_enc

    tile_opt = getattr(model, "tile_opt", "adam")
    for tile, g_cpu in tile_grads.items():
        res = model.cache.get(tile)
        t_ps = list(tile_parameters(res))
        t_gs = [g.to(t_ps[0].device) for g in g_cpu]
        if tile_opt in ("muon", "muon8"):
            muon_step(t_ps, t_gs, model.cache.adam[tile], model.lr, model.weight_decay,
                      quantized=(model.quantized_adam or tile_opt == "muon8"), max_grad_norm=model.grad_clip)
        else:
            adam_step(t_ps, t_gs, model.cache.adam[tile], model.lr, model.weight_decay,
                      quantized=model.quantized_adam, max_grad_norm=model.grad_clip)
        model.cache.mark_dirty(tile)
    core_lr = model.lr * model.core_lr_scale
    if core_lr > 0.0:
        if patcher is not None:
            # Skip emb & norm when patcher owns byte encode/decode so weight_decay doesn't shrink unused Core weights
            r_names = [n for n, _ in model.core.router_parameters()]
            r_state = {**model.core_adam, "names": r_names}
            adam_step(r_params, core_grads[1 : 1 + len(r_params)], r_state, core_lr, model.weight_decay,
                      quantized=model.quantized_adam, max_grad_norm=model.grad_clip)
            model.core_adam.update({k: v for k, v in r_state.items() if k != "names"})
        else:
            adam_step(core_params, core_grads, model.core_adam, core_lr, model.weight_decay,
                      quantized=model.quantized_adam, max_grad_norm=model.grad_clip)
    if model.cfg.aux_free_balance and model.core.router_bias is not None and model.cfg.bias_lr > 0.0:
        bank = model.cfg.n_tiles // model.cfg.waves
        target_share = min(model.cfg.visits, bank) / float(bank)
        with torch.no_grad():
            for w in range(model.cfg.waves):
                rw_last = records[-1][4][w]
                counts = torch.bincount((rw_last - w * bank).reshape(-1), minlength=bank).float() / rw_last[..., 0].numel()
                wb = model.core.router_bias[w * bank : (w + 1) * bank]
                wb.add_(model.cfg.bias_lr * torch.sign(target_share - counts))
                wb.sub_(wb.mean())
                wb.clamp_(-0.5, 0.5)
    if model.specialist_step_hook is not None:
        model.specialist_step_hook(model, core_grads)
    if opt is not None:
        if model.grad_clip > 0.0:
            h_params = [p for pg in opt.param_groups for p in pg["params"] if p.grad is not None]
            if h_params:
                torch.nn.utils.clip_grad_norm_(h_params, model.grad_clip)
        opt.step()
    if model.episodic_mem is not None and patcher is None:
        with torch.no_grad():
            ro_logits = (step_logits[-1] if ouro_active else logits).detach()
            tok_ce = F.cross_entropy(ro_logits[:, :-1].reshape(-1, ro_logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none")
            surprisal = torch.zeros(tokens.size(0), tokens.size(1), device=tokens.device)
            surprisal[:, :-1] = tok_ce.view(tokens.size(0), tokens.size(1) - 1)
            emb_dist = (u0.detach() - u0.detach().mean(dim=1, keepdim=True)).norm(dim=-1)
            def _z(t: torch.Tensor) -> torch.Tensor:
                return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
            ep_sal = _z(surprisal) + _z(emb_dist)
            model.episodic_mem.update(records[-1][3], ep_sal, tokens)
    return {
        "loss": float(ce_loss.detach()), "aux_entropy_loss": float(aux_loss.detach()),
        "compression_ratio": compression_ratio,
        "delib_steps": steps_taken, "mean_depth": mean_depth, "visited": len(visited_all),
        "patch_count": u0.size(1) if patcher is not None else tokens.size(1),
        "peak_resident": model.cache.peak_resident,
    }
