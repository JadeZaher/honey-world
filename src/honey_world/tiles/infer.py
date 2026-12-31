"""Inference, incremental wave-cached generation, live test-time fast-weight commits, and flower tag routing."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .model import batch_grid

if TYPE_CHECKING:
    from .step import TiledModel

DOC_END = 3
_FLOWER_PREFIX_3 = {b"F1A": 0, b"F1B": 1, b"F1C": 2}
_FLOWER_PREFIX_2 = {b"F2": 3, b"F3": 4, b"F4": 5, b"F5": 5}


def has_explicit_flower_tag(tokens: torch.Tensor) -> bool:
    """Return True if any row in `tokens` contains `[FLOWER:` after its latest `DOC_END`."""
    marker = b"[FLOWER:"
    for row in tokens.detach().cpu().tolist():
        raw = bytes(b for b in row if 0 <= b < 256)
        last_end = raw.rfind(b"\x03")
        buf = raw[last_end + 1 :] if last_end >= 0 else raw
        if marker in buf:
            return True
    return False


def extract_flower_ids(tokens: torch.Tensor, n_regions: int, fallback: torch.Tensor | None = None) -> torch.Tensor | None:
    """Collision-free flower region IDs after latest `0x03`, persisting `fallback` across continuation windows."""
    if n_regions <= 1:
        return None
    marker = b"[FLOWER:"
    fb_list = fallback.detach().cpu().tolist() if fallback is not None else None
    ids: list[int] = []
    for bi, row in enumerate(tokens.detach().cpu().tolist()):
        raw = bytes(b for b in row if 0 <= b < 256)
        last_end = raw.rfind(b"\x03")
        buf = raw[last_end + 1 :] if last_end >= 0 else raw
        pos = buf.rfind(marker)
        if pos >= 0 and pos + len(marker) + 2 <= len(buf):
            end = buf.find(b"]", pos + len(marker))
            span = buf[pos + len(marker) : (end if end > 0 else pos + len(marker) + 12)].upper()
            if span[:3] in _FLOWER_PREFIX_3:
                ids.append(_FLOWER_PREFIX_3[span[:3]] % n_regions)
            elif span[:2] in _FLOWER_PREFIX_2:
                ids.append(_FLOWER_PREFIX_2[span[:2]] % n_regions)
            else:
                h = 0
                for byte in span:
                    h = (h * 131 + byte) & 0xFFFFFFFF
                ids.append(h % n_regions)
        elif last_end < 0 and fb_list is not None and bi < len(fb_list):
            ids.append(int(fb_list[bi]) % n_regions)
        else:
            ids.append(bi % n_regions)
    return torch.tensor(ids, dtype=torch.long, device=tokens.device)


def post_doc_end_mask_flat(tokens: torch.Tensor) -> torch.Tensor:
    """Flat boolean mask [B*T] keeping only positions strictly after the latest `DOC_END (0x03)` per row."""
    b, t = tokens.shape
    mask = torch.ones((b, t), dtype=torch.bool, device=tokens.device)
    has_end = tokens == DOC_END
    if not has_end.any():
        return mask.reshape(-1)
    for bi in range(b):
        nz = has_end[bi].nonzero(as_tuple=True)[0]
        if nz.numel() > 0:
            mask[bi, : int(nz[-1].item()) + 1] = False
    return mask.reshape(-1)


def visit_positions(routes: torch.Tensor, tile: int) -> torch.Tensor:
    """Flattened indices of the [B, T] positions that visit `tile`."""
    return (routes == tile).any(dim=-1).reshape(-1).nonzero(as_tuple=True)[0]


def visit_gates(routes: torch.Tensor, gates: torch.Tensor | None, tile: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Flattened indices and matching scalar gates [n, 1] for positions visiting `tile`."""
    match = routes == tile
    index = match.any(dim=-1).reshape(-1).nonzero(as_tuple=True)[0]
    if gates is None or index.numel() == 0:
        return index, None
    g_sum = (gates * match.to(gates.dtype)).sum(dim=-1).reshape(-1)
    return index, g_sum[index].unsqueeze(-1)


def sum_tiles(model: TiledModel, ctx: torch.Tensor, tokens: torch.Tensor, routes: torch.Tensor | None = None,
              gates: torch.Tensor | None = None, wave: int = 0,
              velocity: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted sum of visited tile outputs per position [B*T, D] within `wave`, one tile resident at a time."""
    if routes is None:
        bias = model.pheromone.route_affinity(ctx.detach()) if model.pheromone is not None else None
        routes, gates = model.core.route_gates(
            ctx.detach(), route_bias=bias, wave=wave, cap_active=False,
            velocity=velocity.detach() if (model.cfg.diff_route_vel and velocity is not None) else None,
        )
    seq, pos = batch_grid(tokens)
    tile_sum = torch.zeros_like(ctx).reshape(-1, ctx.size(-1))
    vel_flat = velocity.reshape(-1, ctx.size(-1)).detach() if (model.cfg.wave_velocity and velocity is not None) else None
    with torch.no_grad():
        for tile in torch.unique(routes).tolist():
            index, g_tile = visit_gates(routes, gates, tile)
            x, flat, s, p, all_seq, width = model._tile_inputs(ctx, index, seq, pos)
            p_vec = model.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if model.pheromone is not None else None
            d_mem = None
            if model.delta_pheromone is not None and model.core.w_pq is not None and model.core.w_po is not None:
                d_mem = (model.delta_pheromone.tile_matrix(tile, x.device, tokens.size(0)), model.core.w_pq, model.core.w_po)
            vel_vis = vel_flat[index] if vel_flat is not None else None
            ep_ctx = model.episodic_mem.wave_context(wave, x.device, tokens.size(0)) if model.episodic_mem is not None else None
            out = model.cache.get(tile)(x.detach(), flat.detach(), s, p, all_seq, width,
                                        pheromone=p_vec, act_pheromone=p_vec, delta_mem=d_mem,
                                        velocity=vel_vis, episodic=ep_ctx)
            tile_sum[index] += out * g_tile if g_tile is not None else out
    return tile_sum


@torch.no_grad()
def predict(model: TiledModel, tokens: torch.Tensor) -> torch.Tensor:
    """Next-byte logits [B, T, vocab] across `cfg.waves` disjoint waves with no parameter update."""
    if model.delta_pheromone is not None and model.delta_pheromone.n_regions > 1 and has_explicit_flower_tag(tokens):
        f_ids = extract_flower_ids(tokens, model.delta_pheromone.n_regions, fallback=model.delta_pheromone.active_flower)
        model.delta_pheromone.refresh_flower_view(f_ids)
    u = model.core.emb(tokens)
    scale = model.cfg.residual_scale
    u_prev: torch.Tensor | None = None
    for w in range(model.cfg.waves):
        vel_w = (u - u_prev) if ((model.cfg.wave_velocity or model.cfg.diff_route_vel) and u_prev is not None) else None
        delta = sum_tiles(model, u, tokens, wave=w, velocity=vel_w)
        u_prev = u
        u = u + scale * delta.view_as(u)
    return model.core.logits(u)


@torch.no_grad()
def commit_window_fast_state(model: TiledModel, tokens: torch.Tensor, commit_from: int = 0) -> None:
    """Commit newly evicted positions `>= commit_from` of `tokens` [B, T] into fast-weight / episodic banks."""
    has_delta = model.delta_pheromone is not None and model.core.w_pk is not None and model.core.w_pv is not None and model.core.w_beta is not None
    has_ep = model.episodic_mem is not None
    if not has_delta and not has_ep:
        return
    new_slice = tokens[:, commit_from:]
    if new_slice.numel() == 0:
        return
    u0 = model.core.emb(tokens)
    scale = model.cfg.residual_scale
    seq, pos = batch_grid(tokens)
    post_flat = post_doc_end_mask_flat(tokens) if (has_delta and model.delta_pheromone.cfg.reset_on_doc_end) else None
    staged_delta: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    staged_sal: list[torch.Tensor] = []
    emb_dist = (u0 - u0.mean(dim=1, keepdim=True)).norm(dim=-1)
    sal_flat = ((emb_dist - emb_dist.mean(dim=1, keepdim=True)) / (emb_dist.std(dim=1, keepdim=True, unbiased=False) + 1e-6)).reshape(-1)
    delib = getattr(model, "deliberation", None)
    patcher = getattr(model, "patcher", None)
    n_loops = delib.cfg.max_steps if (delib is not None and patcher is None) else 1
    z = u0
    u_waves: list[torch.Tensor] = []
    for loop_i in range(n_loops):
        u_in = delib.step_norm(z + delib.anchor_proj(u0)) if (delib is not None and patcher is None) else z
        u = u_in
        u_waves = []
        u_prev: torch.Tensor | None = None
        for w in range(model.cfg.waves):
            u_waves.append(u)
            vel_w = (u - u_prev) if ((model.cfg.wave_velocity or model.cfg.diff_route_vel) and u_prev is not None) else None
            bias = model.pheromone.route_affinity(u) if model.pheromone is not None else None
            rw, gw = model.core.route_gates(u, route_bias=bias, wave=w, cap_active=False, velocity=vel_w if model.cfg.diff_route_vel else None)
            tile_sum = torch.zeros_like(u).reshape(-1, u.size(-1))
            vel_flat = vel_w.reshape(-1, u.size(-1)) if (model.cfg.wave_velocity and vel_w is not None) else None
            ep_ctx = model.episodic_mem.wave_context(w, u.device, tokens.size(0)) if has_ep else None
            for tile in torch.unique(rw).tolist():
                index, g_tile = visit_gates(rw, gw, tile)
                x, flat, s, p, all_seq, width = model._tile_inputs(u, index, seq, pos)
                p_vec = model.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if model.pheromone is not None else None
                d_mem = (model.delta_pheromone.tile_matrix(tile, x.device, tokens.size(0)), model.core.w_pq, model.core.w_po) if has_delta else None
                vel_vis = vel_flat[index] if vel_flat is not None else None
                out, att_ctx = model.cache.get(tile)(
                    x, flat, s, p, all_seq, width, pheromone=p_vec, act_pheromone=p_vec,
                    delta_mem=d_mem, return_attended=True, velocity=vel_vis, episodic=ep_ctx,
                )
                if has_delta and loop_i == n_loops - 1:
                    valid = p >= commit_from
                    if post_flat is not None:
                        valid = valid & post_flat[index]
                    if valid.any():
                        staged_delta.append((tile, att_ctx[valid].detach(), out[valid].detach(), s[valid]))
                        staged_sal.append(sal_flat[index[valid]])
                tile_sum[index] += out * g_tile if g_tile is not None else out
            if w < model.cfg.waves - 1 or has_ep or (delib is not None and patcher is None):
                u_prev = u
                u = u + scale * tile_sum.view_as(u)
        if delib is not None and patcher is None:
            z = z + delib.gate_delta(u_in, u - u_in)
        else:
            z = u
    u = z
    if has_delta:
        flower_ids = extract_flower_ids(new_slice, model.delta_pheromone.n_regions, fallback=model.delta_pheromone.active_flower)
        doc_end = (new_slice == DOC_END).any(dim=1)
        model.delta_pheromone.update_out_of_place(
            staged_delta, model.core.w_pk, model.core.w_pv, model.core.w_beta,
            detach=True, salience_list=staged_sal, flower_ids=flower_ids, doc_end_mask=doc_end,
        )
    if has_ep:
        # Match train-time salience using surprisal + emb_dist (free from the already-computed wave output `u`).
        logits = model.core.logits(u)
        tok_ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none")
        surprisal = torch.zeros(tokens.size(0), tokens.size(1), device=tokens.device)
        surprisal[:, :-1] = tok_ce.view(tokens.size(0), tokens.size(1) - 1)
        def _z(t: torch.Tensor) -> torch.Tensor:
            return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
        ep_sal = _z(surprisal) + _z(emb_dist)
        model.episodic_mem.update(u_waves, ep_sal, tokens, commit_from=commit_from)


@torch.no_grad()
def _prefill_waves(model: TiledModel, tokens: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Prefill per-wave input caches `u_waves[w]` [1, L, D] and return (u_waves, last_logits [1, vocab])."""
    if model.delta_pheromone is not None and model.delta_pheromone.n_regions > 1 and has_explicit_flower_tag(tokens):
        f_ids = extract_flower_ids(tokens, model.delta_pheromone.n_regions, fallback=model.delta_pheromone.active_flower)
        model.delta_pheromone.refresh_flower_view(f_ids)
    u = model.core.emb(tokens)
    scale = model.cfg.residual_scale
    u_waves: list[torch.Tensor] = []
    u_prev: torch.Tensor | None = None
    for w in range(model.cfg.waves):
        u_waves.append(u)
        vel_w = (u - u_prev) if ((model.cfg.wave_velocity or model.cfg.diff_route_vel) and u_prev is not None) else None
        delta = sum_tiles(model, u, tokens, wave=w, velocity=vel_w)
        u_prev = u
        u = u + scale * delta.view_as(u)
    return u_waves, model.core.logits(u[:, -1:, :]).squeeze(1)


@torch.no_grad()
def _step_one_wave_cache(
    model: TiledModel,
    u_waves: list[torch.Tensor],
    next_tok: torch.Tensor,
    sticky_routes: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor | None]]]:
    """Append 1 token [1, 1] to `u_waves`, evaluating only the `visits` tiles routed (or sticky-cached) at the last position."""
    u_cur = model.core.emb(next_tok)
    scale = model.cfg.residual_scale
    dev = u_cur.device
    s_one = torch.zeros(1, dtype=torch.long, device=dev)
    used_routes: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    u_prev_cur: torch.Tensor | None = None
    for w in range(model.cfg.waves):
        u_full = torch.cat([u_waves[w], u_cur], dim=1)
        u_waves[w] = u_full
        length = u_full.size(1)
        if sticky_routes is not None and w < len(sticky_routes):
            rw_last, gw_last = sticky_routes[w]
        else:
            bias = model.pheromone.route_affinity(u_full) if model.pheromone is not None else None
            vel_full = (u_full - u_waves[w - 1]) if (model.cfg.diff_route_vel and w >= 1) else None
            rw_all, gw_all = model.core.route_gates(u_full, route_bias=bias, wave=w, cap_active=False, velocity=vel_full)
            rw_last = rw_all[0, -1]
            gw_last = gw_all[0, -1] if gw_all is not None else None
        used_routes.append((rw_last, gw_last))
        flat = u_full.reshape(length, u_full.size(-1))
        x_last = u_cur.reshape(1, -1)
        vel_last = (u_cur - u_prev_cur).reshape(1, -1) if (model.cfg.wave_velocity and u_prev_cur is not None) else None
        p_one = torch.tensor([length - 1], dtype=torch.long, device=dev)
        all_seq = torch.zeros(length, dtype=torch.long, device=dev)
        delta_last = torch.zeros_like(x_last)
        for slot, tile_id in sorted(enumerate(rw_last.tolist()), key=lambda pair: pair[1]):
            p_vec = model.pheromone.tile_context(tile_id, dev, batch_size=1) if model.pheromone is not None else None
            d_mem = None
            if model.delta_pheromone is not None and model.core.w_pq is not None and model.core.w_po is not None:
                d_mem = (model.delta_pheromone.tile_matrix(tile_id, dev, 1), model.core.w_pq, model.core.w_po)
            ep_ctx = model.episodic_mem.wave_context(w, dev, 1) if model.episodic_mem is not None else None
            out = model.cache.get(tile_id)(x_last, flat, s_one, p_one, all_seq, length,
                                           pheromone=p_vec, act_pheromone=p_vec, delta_mem=d_mem,
                                           velocity=vel_last, episodic=ep_ctx)
            delta_last = delta_last + (out * gw_last[slot] if gw_last is not None else out)
        u_prev_cur = u_cur
        u_cur = u_cur + scale * delta_last.unsqueeze(0)
    return model.core.logits(u_cur).squeeze(1), used_routes


@torch.no_grad()
def generate_fast(
    model: TiledModel,
    prompt: list[int],
    max_new: int,
    width: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 7,
    stop_on_eos: bool = False,
    stop_on_newline: bool = False,
    reset_memory: bool = True,
    live_memory: bool = True,
    sticky_decode_span: int = 0,
) -> list[int]:
    """Incremental wave-cached generation (routes 1 token/step; non-overlapping fast-weight commits across windows)."""
    if max_new <= 0:
        return []
    dev = model.core.emb.weight.device
    if reset_memory:
        model.reset_fast_state(1)
    seq = list(prompt) if prompt else [0]
    stride = max(1, width // 2)
    cursor = 0
    committed_idx = 0
    while len(seq) - cursor > width:
        win_end = cursor + width
        if live_memory:
            win = torch.tensor([seq[cursor:win_end]], dtype=torch.long, device=dev)
            commit_window_fast_state(model, win, commit_from=max(0, committed_idx - cursor))
            committed_idx = win_end
        cursor += stride
    active = torch.tensor([seq[cursor:]], dtype=torch.long, device=dev)
    u_waves, logits = _prefill_waves(model, active)
    gen = torch.Generator(device=dev).manual_seed(seed)
    emitted: list[int] = []
    sticky_routes: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None
    sticky_rem = 0
    for i in range(max_new):
        if temperature <= 0.0:
            nxt = int(logits[0].argmax().item())
        else:
            probs = F.softmax(logits[0] / max(temperature, 1e-5), dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            sp[cs - sp > top_p] = 0.0
            sp = sp / sp.sum().clamp_min(1e-12)
            nxt = int(si[torch.multinomial(sp, 1, generator=gen)].item())
        if (stop_on_eos and nxt == DOC_END) or (stop_on_newline and nxt == 10 and len(emitted) > 0):
            break
        emitted.append(nxt)
        seq.append(nxt)
        if i == max_new - 1:
            break
        if u_waves[0].size(1) >= width:
            win_start = len(seq) - 1 - width
            win_end = len(seq) - 1
            if live_memory:
                win = torch.tensor([seq[win_start:win_end]], dtype=torch.long, device=dev)
                commit_window_fast_state(model, win, commit_from=max(0, committed_idx - win_start))
                committed_idx = win_end
            tail = torch.tensor([seq[-stride:]], dtype=torch.long, device=dev)
            u_waves, logits = _prefill_waves(model, tail)
            sticky_routes, sticky_rem = None, 0
        else:
            use_sticky = sticky_routes if (sticky_decode_span > 0 and sticky_rem > 0 and nxt != 10) else None
            logits, used_routes = _step_one_wave_cache(model, u_waves, torch.tensor([[nxt]], dtype=torch.long, device=dev), sticky_routes=use_sticky)
            if sticky_decode_span > 0:
                if use_sticky is None:
                    sticky_routes = used_routes
                    sticky_rem = sticky_decode_span - 1
                else:
                    sticky_rem -= 1
    return emitted


@torch.no_grad()
def greedy(model: TiledModel, prompt: list[int], max_new: int, width: int = 256) -> list[int]:
    """Greedy continuation of a byte prompt; preserves caller fast-weight memory."""
    if len(prompt) + max_new <= width:
        return generate_fast(model, prompt, max_new, width=width, temperature=0.0, reset_memory=False, live_memory=False)
    if model.delta_pheromone is None:
        seq = list(prompt)
        dev = model.core.emb.weight.device
        for _ in range(max_new):
            x = torch.tensor([seq[-width:]], device=dev)
            seq.append(int(predict(model, x)[0, -1].argmax()))
        return seq[len(prompt):]
    return generate_fast(model, prompt, max_new, width=width, temperature=0.0, reset_memory=False, live_memory=True)
