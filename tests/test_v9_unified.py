"""Tests for V9-C5: Ouro + Titans-MAC fusion & exact O(sqrt(K)) factored Product-Key search."""
from __future__ import annotations

import time

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.deliberate import DeliberationConfig
from honey_world.tiles.episodic import DOC_END, EpisodicConfig
from honey_world.tiles.hierarchy import attach_hierarchy
from honey_world.tiles.infer import commit_window_fast_state
from honey_world.tiles.model import Core, TilesConfig


def test_ouro_plus_titans_mac_step_commit_reset_and_roundtrip(tmp_path) -> None:
    dst = tmp_path / "ouro_mac"
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        attn_out_proj=True, qk_norm=True, episodic_slots=16,
    )
    ep_cfg = EpisodicConfig(slots=16, write_per_window=16, reset_on_doc_end=True, momentum=0.7)
    m = build(cfg, dst, capacity=4, seed=7, packed_slab=True, quantized_adam=True, episodic_cfg=ep_cfg)
    m.tile_opt = "muon8"
    attach_hierarchy(m, delib_cfg=DeliberationConfig(d_model=32, max_steps=3, ouro_mode=True, ouro_beta=0.05))

    x1 = torch.randint(32, 90, (2, 16))
    x2 = torch.randint(32, 90, (2, 16))
    info1 = m.step(x1)
    assert torch.isfinite(torch.tensor(info1["loss"]))
    assert m.episodic_mem is not None and int(m.episodic_mem.valid.sum().item()) > 0

    # Step 2 reads populated episodic memory through Ouro waves and writes back.
    before_q = m.cache.get(0).q.weight.detach().clone()
    info2 = m.step(x2)
    assert torch.isfinite(torch.tensor(info2["loss"]))
    assert not torch.allclose(before_q, m.cache.get(0).q.weight.detach())

    # Trailing DOC_END resets stream 0 only.
    x_eos = x2.clone()
    x_eos[0, -1] = DOC_END
    m.step(x_eos)
    assert int(m.episodic_mem.valid[:, 0].sum().item()) == 0
    assert int(m.episodic_mem.valid[:, 1].sum().item()) > 0

    # Inference commit_window_fast_state runs looped Ouro waves and populates episodic_mem.
    m.reset_fast_state(1)
    commit_window_fast_state(m, torch.randint(32, 90, (1, 16)), commit_from=0)
    assert m.episodic_mem.wave_context(0, torch.device("cpu"), 1) is not None

    m.save(dst)
    reloaded = load(dst, capacity=4, l2_tiles=4, packed_slab=True)
    assert reloaded.episodic_mem is not None and reloaded.episodic_mem.slots == 16
    assert reloaded.deliberation is not None and reloaded.deliberation.cfg.ouro_mode is True


def test_factored_pk_topk_exact_parity_k1024_and_1m_speed() -> None:
    cfg = TilesConfig(
        vocab_size=257, d_model=64, n_tiles=1024, visits=4, ffn_mult=2, n_heads=2,
        product_key_routing=True, pk_dim=32, waves=2,
    )
    core = Core(cfg, seed=7)
    r_in = torch.randn(4, 16, 64)
    full_v, full_i = core._base_router_logits(r_in, 1024).topk(4, dim=-1)
    fact_v, fact_i = core.factored_pk_topk(r_in, k=4)
    assert torch.allclose(full_v, fact_v, atol=1e-6)
    assert torch.equal(full_i, fact_i)

    # 1,000,000-tile (S=1,000) CPU speed micro-benchmark (< 5 ms/query).
    cfg_1m = TilesConfig(
        vocab_size=257, d_model=64, n_tiles=1_000_000, visits=4, ffn_mult=2, n_heads=2,
        product_key_routing=True, pk_dim=32, waves=2,
    )
    core_1m = Core(cfg_1m, seed=7)
    q = torch.randn(1, 1, 64)
    # Warm up
    _ = core_1m.factored_pk_topk(q, k=4)
    t0 = time.perf_counter()
    for _ in range(20):
        tv, ti = core_1m.factored_pk_topk(q, k=4)
    ms = 1000.0 * (time.perf_counter() - t0) / 20.0
    assert tv.shape == (1, 1, 4) and ti.shape == (1, 1, 4)
    assert int(ti.max().item()) < 1_000_000
    assert ms < 5.0, f"1M-tile factored_pk_topk too slow: {ms:.2f} ms"


def test_dev_bits_uses_hierarchical_predict_for_ouro_plus_mac() -> None:
    import math
    import numpy as np
    import torch.nn.functional as F
    from honey_world.text_data import ByteCorpus
    from honey_world.tiles.hierarchy import hierarchical_predict
    from honey_world.tiles.infer import predict
    from honey_world.tiles.train import dev_bits

    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        attn_out_proj=True, qk_norm=True, episodic_slots=16,
    )
    m = build(cfg, None, capacity=4, seed=7, episodic_cfg=EpisodicConfig(slots=16, write_per_window=16))
    attach_hierarchy(m, delib_cfg=DeliberationConfig(d_model=32, max_steps=3, ouro_mode=True, ouro_beta=0.05))
    # Force non-trivial anchor_proj so Ouro logits strictly differ from flat 1-pass predict().
    with torch.no_grad():
        m.deliberation.anchor_proj.weight.normal_(0.0, 0.25)

    win = 16
    raw = np.arange(win * 40, dtype=np.uint8) % 90 + 32
    corpus = ByteCorpus(raw, window=win, dev_fraction=0.1)
    # Manually compute 1-pair expected bpb using hierarchical_predict vs flat predict.
    base = corpus.dev_start
    w1 = torch.from_numpy(np.asarray(corpus.data[base : base + win], dtype=np.int64)).unsqueeze(0)
    w2 = torch.from_numpy(np.asarray(corpus.data[base + win : base + 2 * win], dtype=np.int64)).unsqueeze(0)
    m.episodic_mem.reset(1)
    commit_window_fast_state(m, w1, commit_from=0)
    h_logits, _ = hierarchical_predict(m, w2)
    f_logits = predict(m, w2)
    h_bpb = F.cross_entropy(h_logits[:, :-1].reshape(-1, h_logits.size(-1)), w2[:, 1:].reshape(-1)).item() / math.log(2)
    f_bpb = F.cross_entropy(f_logits[:, :-1].reshape(-1, f_logits.size(-1)), w2[:, 1:].reshape(-1)).item() / math.log(2)
    assert abs(h_bpb - f_bpb) > 1e-3, "Test setup must separate Ouro vs flat logits"

    got = dev_bits(m, corpus, torch.device("cpu"), windows=2)
    assert abs(got - h_bpb) < 1e-4, f"dev_bits must use hierarchical_predict ({h_bpb:.5f}), got {got:.5f} (flat={f_bpb:.5f})"
