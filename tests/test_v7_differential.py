"""Tests for Track B Differential Arms V7-F1 (--diff-attn) and V7-F2 (--wave-velocity)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from honey_world.tiles import step as S
from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.infer import _prefill_waves, _step_one_wave_cache, generate_fast, predict, visit_gates
from honey_world.tiles.model import Tile, TilesConfig, batch_grid
from honey_world.tiles.pager import tile_parameters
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
