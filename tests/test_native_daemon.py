"""Tests for Arm V8-R2: NativeContinualDaemon surprise gating, replay mixing, and bit-exact restart."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.daemon import NativeContinualDaemon
from honey_world.tiles.infer import predict
from honey_world.tiles.model import TilesConfig


def test_native_daemon_surprise_replay_and_exact_restart(tmp_path) -> None:
    torch.manual_seed(7)
    pages = tmp_path / "pages"
    watch = tmp_path / "watch"
    state = tmp_path / "state"
    watch.mkdir()
    f1 = watch / "alpha.txt"
    f1.write_text(("def foo(x): return x + 1\n" * 60), encoding="utf-8")

    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=8, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
        chunk_size=16, max_active_tiles=2, diff_route=True, aux_free_balance=True,
        attn_out_proj=True, qk_norm=True,
    )
    m = build(cfg, pages, capacity=4, seed=7, packed_slab=True, quantized_adam=True)
    m.tile_opt = "muon8"
    d = NativeContinualDaemon(m, pages, watch, state, window=64, batch=4, max_replay=32, replay_ratio=0.25, seed=7)

    res1 = d.tick(max_steps=6, lr=1.5e-3, surprise_factor=0.95)
    assert res1["attempted"] == 6 and res1["executed"] >= 1
    assert d.replay.seen >= 4

    # Second file with stop_check interrupting mid-tick (simulated SIGTERM).
    f2 = watch / "beta.txt"
    f2.write_text(("Once upon a time there was a river.\n" * 40), encoding="utf-8")
    calls = {"n": 0}

    def _stop_after_two() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    res2 = d.tick(max_steps=6, lr=1.5e-3, surprise_factor=0.95, stop_check=_stop_after_two)
    assert res2["stopped"] is True and res2["attempted"] == 2

    x = torch.randint(32, 96, (1, 32), dtype=torch.long)
    with torch.no_grad():
        logits_before = predict(m, x)
    step_before, ema_before, seen_before = d.global_step, d.ema_bpb, d.replay.seen

    # Destroy in-memory objects and reload strictly from disk.
    del d, m
    m2 = load(pages, capacity=4, packed_slab=True)
    m2.tile_opt = "muon8"
    m2.quantized_adam = True
    d2 = NativeContinualDaemon(m2, pages, watch, state, window=64, batch=4, max_replay=32, replay_ratio=0.25, seed=7)
    assert d2.global_step == step_before
    assert d2.ema_bpb == ema_before
    assert d2.replay.seen == seen_before
    with torch.no_grad():
        logits_after = predict(m2, x)
    assert torch.allclose(logits_before, logits_after, atol=1e-6), (
        f"Restart drift! max_diff={(logits_before - logits_after).abs().max().item()}"
    )
