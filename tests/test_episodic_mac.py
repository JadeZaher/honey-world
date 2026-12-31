"""Tests for Titans-MAC EpisodicMemoryBank: O(M) bounds, 0x03 reset, grads, save/load, and 4->16 mitosis."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.episodic import DOC_END, EpisodicConfig, EpisodicMemoryBank
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.infer import commit_window_fast_state, generate_fast, predict
from honey_world.tiles.model import TilesConfig


def test_episodic_bank_bounded_reset_and_stream_isolation() -> None:
    bank = EpisodicMemoryBank(n_waves=2, d_model=16, cfg=EpisodicConfig(slots=8, write_per_window=4, decay=0.9, reset_on_doc_end=True), batch_size=2)
    for step in range(10):
        states = [torch.full((2, 12, 16), float(step + 1)), torch.full((2, 12, 16), float(step + 101))]
        sal = torch.arange(12, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
        toks = torch.full((2, 12), 65, dtype=torch.long)
        if step == 5:
            toks[0, -1] = DOC_END  # reset stream 0 only!
        bank.update(states, sal, toks)
        assert bank.mem.shape == (2, 2, 8, 16)
        assert int(bank.valid[0, 1].sum().item()) <= 8
        if step == 5:
            assert int(bank.valid[0, 0].sum().item()) == 0, "Stream 0 must reset after trailing DOC_END"
            assert int(bank.valid[0, 1].sum().item()) > 0, "Stream 1 must remain isolated and intact"


def test_episodic_zero_parity_and_qkv_gradient() -> None:
    cfg0 = TilesConfig(vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
                       alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
                       attn_out_proj=True, qk_norm=True, episodic_slots=0)
    m0 = build(cfg0, None, capacity=4, seed=7)
    x = torch.randint(32, 90, (2, 16))
    y0 = predict(m0, x)

    cfg_ep = TilesConfig(**{**vars(cfg0), "episodic_slots": 8})
    m_ep = build(cfg_ep, None, capacity=4, seed=7, episodic_cfg=EpisodicConfig(slots=8, write_per_window=8))
    # Empty episodic bank -> exact bit parity with episodic_slots=0.
    y_empty = predict(m_ep, x)
    assert torch.allclose(y0, y_empty, atol=1e-6)

    # Populate bank and verify non-zero gradient into tile.q/k/v from prepended episodic slots.
    tile = m_ep.cache.get(0)
    mem = torch.randn(2, 8, 32)
    valid = torch.ones(2, 8, dtype=torch.bool)
    h = torch.randn(2 * 16, 32, requires_grad=True)
    seq = torch.arange(2).repeat_interleave(16)
    pos = torch.arange(16).repeat(2)
    out = tile(h, h, seq, pos, seq, 16, episodic=(mem, valid))
    out.sum().backward()
    assert tile.q.weight.grad is not None and float(tile.q.weight.grad.abs().sum()) > 0.0
    assert tile.k.weight.grad is not None and float(tile.k.weight.grad.abs().sum()) > 0.0
    assert tile.v.weight.grad is not None and float(tile.v.weight.grad.abs().sum()) > 0.0


def test_episodic_save_load_mitosis_and_commit_generate(tmp_path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    cfg = TilesConfig(vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
                      alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
                      attn_out_proj=True, qk_norm=True, episodic_slots=12)
    m = build(cfg, src, capacity=4, seed=7, packed_slab=True, quantized_adam=True,
              episodic_cfg=EpisodicConfig(slots=12, write_per_window=8, reset_on_doc_end=True))
    m.step(torch.randint(32, 90, (2, 16)))
    m.step(torch.randint(32, 90, (2, 16)))
    m.save(src)

    reloaded = load(src, capacity=4, l2_tiles=4, packed_slab=True)
    assert reloaded.episodic_mem is not None and reloaded.episodic_mem.slots == 12
    reloaded.reset_fast_state(1)
    commit_window_fast_state(reloaded, torch.randint(32, 90, (1, 16)), commit_from=0)
    assert reloaded.episodic_mem.wave_context(0, torch.device("cpu"), 1) is not None
    toks = generate_fast(reloaded, [65, 66, 67], max_new=6, width=64, temperature=0.0, reset_memory=False, live_memory=False)
    assert len(toks) == 6

    new_cfg = split_checkpoint(
        src, dst, factor=4, jitter=1e-3, seed=7,
        cfg_overrides={"chunk_size": 32, "max_active_tiles": 2, "diff_route": True, "aux_free_balance": True},
    )
    assert new_cfg.n_tiles == 16 and new_cfg.episodic_slots == 12
    child = load(dst, capacity=8, l2_tiles=16, packed_slab=True)
    assert child.episodic_mem is not None and child.episodic_mem.slots == 12
    child.reset_fast_state(1)
    commit_window_fast_state(child, torch.randint(32, 90, (1, 20)), commit_from=0)
    y = predict(child, torch.randint(32, 90, (1, 16)))
    assert torch.isfinite(y).all()
