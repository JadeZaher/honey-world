"""Tests for Track B Differential Arms V7-F1..V7-F6 (--diff-attn, --wave-velocity, --wave-boost, --diff-route-vel, --cautious-diff-adam, --stale-diff-adam)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from honey_world.tiles import step as S
from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.infer import _prefill_waves, _step_one_wave_cache, generate_fast, predict, visit_gates
from honey_world.tiles.model import Tile, TilesConfig, batch_grid
from honey_world.tiles.pager import _unpack_moment, adam_step, tile_parameters
from honey_world.tiles.train import parameters, train


def test_diff_attn_even_head_dim_guard() -> None:
    cfg = TilesConfig(d_model=12, n_heads=4, n_tiles=2, visits=1, diff_attn=True)
    with pytest.raises(ValueError, match="even"):
        Tile(cfg, seed=0)


def test_diff_attn_flow_and_persistence(tmp_path: Path) -> None:
    cfg = TilesConfig(
        d_model=32,
        n_tiles=4,
        visits=2,
        ffn_mult=2,
        n_heads=4,
        waves=2,
        pre_norm=True,
        residual_scale=0.5,
        qk_norm=True,
        pos_mode="alibi",
        diff_attn=True,
    )
    pages = tmp_path / "pages"
    model = build(cfg, pages, capacity=2, seed=7, packed_slab=True, quantized_adam=True)
    # Parameter count check
    actual_params = sum(p.numel() for p in model.core.parameters()) + sum(
        p.numel() for i in range(cfg.n_tiles) for p in tile_parameters(model.cache.get(i))
    )
    assert parameters(cfg) == actual_params

    # Initial diff_lambda == -0.4
    lam_before = {i: model.cache.get(i).diff_lambda.detach().clone() for i in range(cfg.n_tiles)}
    for v in lam_before.values():
        assert torch.allclose(v, torch.full_like(v, -0.4))

    tokens = torch.randint(0, 64, (2, 24), generator=torch.Generator().manual_seed(11))
    metrics = model.step(tokens)
    assert metrics["loss"] > 0.0
    changed = sum(
        1 for i in range(cfg.n_tiles) if not torch.allclose(model.cache.get(i).diff_lambda.detach(), lam_before[i])
    )
    assert changed > 0, "diff_lambda must receive non-zero gradients and update"

    # Save / load round-trip with packed_slab + quantized_adam
    model.save(pages)
    logits_before = predict(model, tokens)
    reloaded = load(pages, capacity=2, packed_slab=True)
    assert reloaded.cfg.diff_attn is True
    assert torch.allclose(predict(reloaded, tokens), logits_before, atol=1e-5)

    # Exact --resume via train()
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick brown fox jumps over the lazy dog.\n" * 600, encoding="utf-8")
    res_pages = tmp_path / "resume_pages"
    train(
        cfg, str(corpus_path), steps=2, batch=2, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2,
    )
    rep = train(
        cfg, str(corpus_path), steps=4, batch=2, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, resume=True,
    )
    assert rep["curve"][-1]["step"] == 4

    # split_checkpoint compatibility
    grown_pages = tmp_path / "grown_pages"
    new_cfg = split_checkpoint(res_pages, grown_pages, factor=2)
    assert new_cfg.n_tiles == cfg.n_tiles * 2
    assert new_cfg.diff_attn is True
    grown = load(grown_pages, capacity=2, packed_slab=True)
    assert grown.step(tokens)["loss"] > 0.0


def test_wave_velocity_exact_vjp_and_generate_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TilesConfig(
        d_model=16,
        n_tiles=6,
        visits=2,
        ffn_mult=2,
        n_heads=2,
        waves=3,
        pre_norm=True,
        residual_scale=1.0 / 3.0,
        diff_route=True,
        wave_velocity=True,
    )
    model = build(cfg, tmp_path / "vjp_pages", capacity=6, seed=13)
    model.router_balance = 0.0
    # Ensure all tiles are resident and verify parameter count
    tiles = [model.cache.get(i) for i in range(cfg.n_tiles)]
    actual_params = sum(p.numel() for p in model.core.parameters()) + sum(
        p.numel() for t in tiles for p in tile_parameters(t)
    )
    assert parameters(cfg) == actual_params

    tokens = torch.randint(0, 48, (2, 12), generator=torch.Generator().manual_seed(17))

    # 1. Direct unrolled PyTorch autograd reference across all 3 waves
    seq, pos = batch_grid(tokens)
    scale = cfg.residual_scale
    u = model.core.emb(tokens)
    u_prev: torch.Tensor | None = None
    for w in range(cfg.waves):
        rw, gw = model.core.route_gates(u, wave=w)
        flat_u = u.reshape(-1, cfg.d_model)
        vel_flat = (u - u_prev).reshape(-1, cfg.d_model) if (u_prev is not None) else None
        delta = torch.zeros_like(flat_u)
        for tid in torch.unique(rw).tolist():
            index, g_tile = visit_gates(rw, gw, tid)
            vel_vis = vel_flat[index] if vel_flat is not None else None
            out = tiles[tid](flat_u[index], flat_u, seq[index], pos[index], seq, tokens.size(1), velocity=vel_vis)
            delta = delta.index_add(0, index, out * g_tile if g_tile is not None else out)
        u_prev = u
        u = u + scale * delta.view_as(u)
    ref_logits = model.core.logits(u)
    ref_loss = model.core.loss(ref_logits, tokens)

    ref_core_params = [model.core.emb.weight, model.core.router.weight, model.core.norm.weight]
    ref_tile_params = [p for t in tiles for p in tile_parameters(t)]
    ref_grads = torch.autograd.grad(ref_loss, (*ref_core_params, *ref_tile_params), allow_unused=True)
    ref_core_grads = [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(ref_grads[:3], ref_core_params)]
    ref_tile_grads = {}
    offset = 3
    for tid, t in enumerate(tiles):
        tp = tile_parameters(t)
        ref_tile_grads[tid] = [
            g.detach().clone() if g is not None else torch.zeros_like(p)
            for g, p in zip(ref_grads[offset : offset + len(tp)], tp)
        ]
        offset += len(tp)

    # 2. Capture exact Phase-B reverse-wave gradients from TiledModel.step() without mutating weights
    captured_core: list[torch.Tensor] = []
    captured_tiles: dict[int, list[torch.Tensor]] = {}
    tile_adam_to_id = {id(model.cache.adam[tid]): tid for tid in range(cfg.n_tiles)}

    def _capture_adam(params, grads, state, *_args, **_kwargs) -> None:
        if state is model.core_adam:
            captured_core.extend(g.detach().clone() for g in grads)
        else:
            tid = tile_adam_to_id[id(state)]
            captured_tiles[tid] = [g.detach().clone() for g in grads]

    monkeypatch.setattr(S, "adam_step", _capture_adam)
    model.step(tokens)

    assert len(captured_core) == 3
    for name, got, ref in zip(("emb", "router", "norm"), captured_core, ref_core_grads):
        max_err = float((got - ref).abs().max().item())
        assert max_err < 1e-5, f"Core {name} grad mismatch: max_err={max_err}"

    assert len(captured_tiles) > 0
    for tid, got_list in captured_tiles.items():
        for p_idx, (got, ref) in enumerate(zip(got_list, ref_tile_grads[tid])):
            max_err = float((got - ref).abs().max().item())
            assert max_err < 1e-5, f"Tile {tid} param {p_idx} grad mismatch: max_err={max_err}"

    # 3. Verify generate_fast step-by-step logits match full-window predict() within 1e-5
    prompt = [5, 12, 23, 7, 19, 3]
    u_waves, step_logits = _prefill_waves(model, torch.tensor([prompt], dtype=torch.long))
    full_logits = predict(model, torch.tensor([prompt], dtype=torch.long))[:, -1, :]
    assert float((step_logits - full_logits).abs().max().item()) < 1e-5

    seq_toks = list(prompt)
    for _ in range(5):
        nxt = int(step_logits[0].argmax().item())
        seq_toks.append(nxt)
        step_logits, _ = _step_one_wave_cache(model, u_waves, torch.tensor([[nxt]], dtype=torch.long))
        full_logits = predict(model, torch.tensor([seq_toks], dtype=torch.long))[:, -1, :]
        max_err = float((step_logits - full_logits).abs().max().item())
        assert max_err < 1e-5, f"Incremental wave-cache logit mismatch: max_err={max_err}"

    gen_fast = generate_fast(model, prompt, max_new=5, width=32, temperature=0.0, reset_memory=False, live_memory=False)
    assert gen_fast == seq_toks[len(prompt):]


def test_wave_boost_exact_vjp_and_loss_descent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TilesConfig(
        d_model=16,
        n_tiles=6,
        visits=2,
        ffn_mult=2,
        n_heads=2,
        waves=3,
        pre_norm=True,
        residual_scale=1.0 / 3.0,
        diff_route=True,
    )
    model = build(cfg, tmp_path / "boost_pages", capacity=6, seed=19)
    model.router_balance = 0.0
    model.wave_boost = 0.2
    tiles = [model.cache.get(i) for i in range(cfg.n_tiles)]
    tokens = torch.randint(0, 48, (2, 12), generator=torch.Generator().manual_seed(23))

    # 1. Exact unrolled PyTorch autograd reference for top_loss + inter_loss_w + ortho_loss_w
    seq, pos = batch_grid(tokens)
    scale = cfg.residual_scale
    d = cfg.d_model
    norm_w = model.core.norm.weight.detach()
    emb_w = model.core.emb.weight.detach()
    u = model.core.emb(tokens)
    deltas_ref: list[torch.Tensor] = []
    inter_total = torch.zeros((), device=tokens.device)
    ortho_total = torch.zeros((), device=tokens.device)
    for w in range(cfg.waves):
        rw, gw = model.core.route_gates(u, wave=w)
        flat_u = u.reshape(-1, d)
        delta = torch.zeros_like(flat_u)
        for tid in torch.unique(rw).tolist():
            index, g_tile = visit_gates(rw, gw, tid)
            out = tiles[tid](flat_u[index], flat_u, seq[index], pos[index], seq, tokens.size(1))
            delta = delta.index_add(0, index, out * g_tile if g_tile is not None else out)
        deltas_ref.append(delta)
        if w >= 1:
            cos = F.cosine_similarity(delta, deltas_ref[w - 1].detach(), dim=-1)
            ortho_total = ortho_total + (0.05 * model.wave_boost) * F.relu(cos).pow(2).mean()
        u = u + scale * delta.view_as(u)
        if w < cfg.waves - 1:
            h_norm = F.rms_norm(u, (d,)) * norm_w
            inter_logits = (h_norm @ emb_w.T) * (d ** -0.5)
            inter_loss = F.cross_entropy(
                inter_logits[:, :-1].reshape(-1, inter_logits.size(-1)),
                tokens[:, 1:].reshape(-1),
            )
            inter_total = inter_total + (model.wave_boost / (cfg.waves - 1)) * inter_loss
    ref_loss = model.core.loss(model.core.logits(u), tokens) + inter_total + ortho_total

    ref_core_params = [model.core.emb.weight, model.core.router.weight, model.core.norm.weight]
    ref_tile_params = [p for t in tiles for p in tile_parameters(t)]
    ref_grads = torch.autograd.grad(ref_loss, (*ref_core_params, *ref_tile_params), allow_unused=True)
    ref_core_grads = [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(ref_grads[:3], ref_core_params)]
    ref_tile_grads = {}
    offset = 3
    for tid, t in enumerate(tiles):
        tp = tile_parameters(t)
        ref_tile_grads[tid] = [
            g.detach().clone() if g is not None else torch.zeros_like(p)
            for g, p in zip(ref_grads[offset : offset + len(tp)], tp)
        ]
        offset += len(tp)

    # 2. Capture exact Phase-B reverse-wave gradients from TiledModel.step()
    captured_core: list[torch.Tensor] = []
    captured_tiles: dict[int, list[torch.Tensor]] = {}
    tile_adam_to_id = {id(model.cache.adam[tid]): tid for tid in range(cfg.n_tiles)}

    def _capture_adam(params, grads, state, *_args, **_kwargs) -> None:
        if state is model.core_adam:
            captured_core.extend(g.detach().clone() for g in grads)
        else:
            tid = tile_adam_to_id[id(state)]
            captured_tiles[tid] = [g.detach().clone() for g in grads]

    monkeypatch.setattr(S, "adam_step", _capture_adam)
    model.step(tokens)
    monkeypatch.undo()

    for name, got, ref in zip(("emb", "router", "norm"), captured_core, ref_core_grads):
        max_err = float((got - ref).abs().max().item())
        assert max_err < 1e-5, f"wave_boost Core {name} grad mismatch: max_err={max_err}"

    assert len(captured_tiles) > 0
    for tid, got_list in captured_tiles.items():
        for p_idx, (got, ref) in enumerate(zip(got_list, ref_tile_grads[tid])):
            max_err = float((got - ref).abs().max().item())
            assert max_err < 1e-5, f"wave_boost Tile {tid} param {p_idx} grad mismatch: max_err={max_err}"

    # 3. Verify loss decreases cleanly over multiple steps
    model.lr = 5e-3
    losses = [model.step(tokens)["loss"] for _ in range(8)]
    assert losses[-1] < losses[0], f"Expected loss descent with wave_boost=0.2, got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_diff_route_vel_generate_fast_updates_and_persistence(tmp_path: Path) -> None:
    cfg = TilesConfig(
        d_model=16,
        n_tiles=6,
        visits=2,
        ffn_mult=2,
        n_heads=2,
        waves=3,
        pre_norm=True,
        residual_scale=1.0 / 3.0,
        diff_route=True,
        aux_free_balance=True,
        bias_lr=1e-2,
        diff_route_vel=True,
    )
    pages = tmp_path / "drv_pages"
    model = build(cfg, pages, capacity=6, seed=29, packed_slab=True, quantized_adam=True)
    actual_params = sum(p.numel() for p in model.core.parameters()) + sum(
        p.numel() for i in range(cfg.n_tiles) for p in tile_parameters(model.cache.get(i))
    )
    assert parameters(cfg) == actual_params

    # 1. Verify generate_fast == predict logit equivalence within 1e-5
    prompt = [4, 15, 22, 9, 31, 2]
    u_waves, step_logits = _prefill_waves(model, torch.tensor([prompt], dtype=torch.long))
    full_logits = predict(model, torch.tensor([prompt], dtype=torch.long))[:, -1, :]
    assert float((step_logits - full_logits).abs().max().item()) < 1e-5

    seq_toks = list(prompt)
    for _ in range(5):
        nxt = int(step_logits[0].argmax().item())
        seq_toks.append(nxt)
        step_logits, _ = _step_one_wave_cache(model, u_waves, torch.tensor([[nxt]], dtype=torch.long))
        full_logits = predict(model, torch.tensor([seq_toks], dtype=torch.long))[:, -1, :]
        max_err = float((step_logits - full_logits).abs().max().item())
        assert max_err < 1e-5, f"diff_route_vel wave-cache logit mismatch: max_err={max_err}"

    gen_fast = generate_fast(model, prompt, max_new=5, width=32, temperature=0.0, reset_memory=False, live_memory=False)
    assert gen_fast == seq_toks[len(prompt):]

    # 2. Verify router parameters + router_bias update cleanly
    router_before = model.core.router.weight.detach().clone()
    bias_before = model.core.router_bias.detach().clone()
    tokens = torch.randint(0, 48, (2, 16), generator=torch.Generator().manual_seed(31))
    metrics = model.step(tokens)
    assert metrics["loss"] > 0.0
    assert not torch.allclose(model.core.router.weight.detach(), router_before), "router weight must update"
    assert not torch.allclose(model.core.router_bias.detach(), bias_before), "router_bias must update"

    # 3. Verify save / load round-trip + --resume via train()
    model.save(pages)
    logits_before = predict(model, tokens)
    reloaded = load(pages, capacity=6, packed_slab=True)
    assert reloaded.cfg.diff_route_vel is True
    assert torch.allclose(predict(reloaded, tokens), logits_before, atol=1e-5)

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick brown fox jumps over the lazy dog.\n" * 600, encoding="utf-8")
    res_pages = tmp_path / "drv_resume_pages"
    train(
        cfg, str(corpus_path), steps=2, batch=2, resident=3, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, wave_boost=0.2,
    )
    rep = train(
        cfg, str(corpus_path), steps=4, batch=2, resident=3, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, resume=True, wave_boost=0.2,
    )
    assert rep["curve"][-1]["step"] == 4


def test_cautious_diff_adam_zero_extra_bytes_and_sign_masking(tmp_path: Path) -> None:
    # 1. Verify sign-alignment masking and 0 extra tensors in quantized INT8 state
    p_base = torch.ones((4, 8), dtype=torch.float32)
    p_caut = torch.ones((4, 8), dtype=torch.float32)
    state_base: dict = {"step": 0, "names": ["w"]}
    state_caut: dict = {"step": 0, "names": ["w"]}

    # Step 1: positive gradient establishes positive momentum m_prev > 0
    g1 = torch.full((4, 8), 2.0)
    adam_step([p_base], [g1.clone()], state_base, lr=0.1, weight_decay=0.0, quantized=True, cautious_diff=False)
    adam_step([p_caut], [g1.clone()], state_caut, lr=0.1, weight_decay=0.0, quantized=True, cautious_diff=True)

    # Identical serialized moment structure (0 extra keys/tensors)
    assert set(state_caut.keys()) == set(state_base.keys())
    for idx in (0, 1):
        assert state_caut["w"][idx][0].shape == state_base["w"][idx][0].shape
        assert state_caut["w"][idx][0].dtype == state_base["w"][idx][0].dtype

    # Step 2: first two rows have small negative grad (anti-aligned with strong positive m_prev),
    # last two rows have positive grad (aligned with m_prev)
    p_before = p_caut.clone()
    g2 = torch.cat([torch.full((2, 8), -0.05), torch.full((2, 8), 1.0)], dim=0)
    adam_step([p_caut], [g2], state_caut, lr=0.1, weight_decay=0.0, quantized=True, cautious_diff=True)

    # Anti-aligned rows (u_hat * g <= 0) must be masked to exact zero update
    assert torch.allclose(p_caut[:2], p_before[:2], atol=0.0), "Anti-aligned coordinates must receive 0 update"
    # Aligned rows (u_hat * g > 0) must move in the negative gradient direction
    assert (p_caut[2:] < p_before[2:]).all(), "Aligned coordinates must update"

    # 2. Verify TiledModel training + exact --resume equivalence
    cfg = TilesConfig(
        d_model=16, n_tiles=4, visits=2, ffn_mult=2, n_heads=2, waves=2, pre_norm=True, residual_scale=0.5,
    )
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick brown fox jumps over the lazy dog.\n" * 600, encoding="utf-8")

    full_pages = tmp_path / "full_pages"
    rep_full = train(
        cfg, str(corpus_path), steps=4, batch=2, resident=2, lr=1e-3, seed=11,
        device=torch.device("cpu"), root=full_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, cautious_diff_adam=True,
    )

    res_pages = tmp_path / "res_pages"
    train(
        cfg, str(corpus_path), steps=2, batch=2, resident=2, lr=1e-3, seed=11,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, cautious_diff_adam=True,
    )
    rep_res = train(
        cfg, str(corpus_path), steps=4, batch=2, resident=2, lr=1e-3, seed=11,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, resume=True, cautious_diff_adam=True,
    )
    assert rep_res["curve"][-1]["step"] == 4
    assert rep_res["curve"][-1]["dev_bpb"] == rep_full["curve"][-1]["dev_bpb"]


def test_stale_diff_adam_decays_dormant_tile_momentum(tmp_path: Path) -> None:
    # 1. Verify dt=10 decays m_prev by 0.9**9 and records last_global_step
    p = torch.ones((2, 4), dtype=torch.float32)
    state: dict = {"step": 0, "names": ["w"]}
    g1 = torch.full((2, 4), 1.0)
    adam_step([p], [g1], state, lr=0.01, weight_decay=0.0, quantized=False, stale_diff=True, global_step=1)
    assert state["last_global_step"] == 1
    m_after_1 = state["w"][0].clone()  # 0.1

    # Skip 9 steps: wake up at global_step=11 (dt=10) with zero gradient so m_new = 0.9 * (m_prev * 0.9**9) = m_prev * 0.9**10
    g_zero = torch.zeros((2, 4))
    adam_step([p], [g_zero], state, lr=0.01, weight_decay=0.0, quantized=False, stale_diff=True, global_step=11)
    assert state["last_global_step"] == 11
    expected_m = (m_after_1 * (0.9 ** 9)) * 0.9
    assert torch.allclose(state["w"][0], expected_m, atol=1e-6), f"Expected {expected_m}, got {state['w'][0]}"

    # 2. Train multi-tile TiledModel (max_active_tiles < bank) across save/load + --resume
    cfg = TilesConfig(
        d_model=16, n_tiles=8, visits=1, ffn_mult=2, n_heads=2, waves=2,
        pre_norm=True, residual_scale=0.5, max_active_tiles=2,
    )
    pages = tmp_path / "stale_pages"
    model = build(cfg, pages, capacity=2, seed=17, packed_slab=True, quantized_adam=True, stale_diff_adam=True)
    tokens = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(19))
    for _ in range(3):
        model.step(tokens)
    assert model._step_counter == 3
    assert model.core_adam["global_step"] == 3
    model.save(pages)

    reloaded = load(pages, capacity=2, packed_slab=True)
    assert reloaded._step_counter == 3
    reloaded.stale_diff_adam = True
    reloaded.step(tokens)
    assert reloaded._step_counter == 4

    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("The quick brown fox jumps over the lazy dog.\n" * 600, encoding="utf-8")
    res_pages = tmp_path / "stale_res_pages"
    train(
        cfg, str(corpus_path), steps=2, batch=2, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, stale_diff_adam=True,
    )
    rep = train(
        cfg, str(corpus_path), steps=4, batch=2, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=res_pages, eval_every=2, sample_bytes=0,
        packed_slab=True, quantized_adam=True, save_every=2, resume=True, stale_diff_adam=True,
    )
    assert rep["curve"][-1]["step"] == 4
