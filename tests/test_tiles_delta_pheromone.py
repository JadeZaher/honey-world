"""Flow tests for Arm P2 Rev 2: Contextual Delta-Rule Fast-Weight Matrix Pheromones."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from honey_world.tiles.delta_pheromone import DeltaPheromoneConfig, DeltaPheromoneField
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.step import build, load


def test_delta_pheromone_stores_and_retrieves_multiple_orthogonal_bindings():
    """A rank-16 fast-weight matrix S must store 8 distinct (key -> value) entity bindings
    and retrieve each with high cosine similarity (impossible for a single vector trail)."""
    r = 16
    field = DeltaPheromoneField(n_tiles=2, cfg=DeltaPheromoneConfig(rank=r, decay=0.0, alpha=8.0), batch_size=1)
    # 8 orthogonal unit keys and 8 distinct values
    keys = torch.eye(r)[:8]
    torch.manual_seed(7)
    vals = torch.tanh(torch.randn(8, r))

    # Identity projections with high beta gate so Delta-Rule writes all 8 pairs cleanly
    w_pk = nn.Linear(r, r, bias=False)
    w_pv = nn.Linear(r, r, bias=False)
    w_beta = nn.Linear(r, 1, bias=True)
    with torch.no_grad():
        w_pk.weight.copy_(torch.eye(r))
        w_pv.weight.copy_(torch.eye(r))
        w_beta.weight.zero_()
        w_beta.bias.fill_(10.0)  # sigmoid(10) ~ 1.0

    seq = torch.zeros(8, dtype=torch.long)
    field.update_out_of_place([(0, keys, torch.atanh(vals.clamp(-0.99, 0.99)), seq)], w_pk, w_pv, w_beta, detach=True)
    retrieved = field.read(field.tile_matrix(0, torch.device("cpu"), 1), keys, seq)
    cos = F.cosine_similarity(retrieved, vals, dim=-1)
    assert float(cos.min()) > 0.99


def test_p2_delta_pheromone_end_to_end_cross_window_gradient_and_checkpoint(tmp_path):
    """Arm P2 Rev 2: 2-window sequential step on 2-wave 4H-ALiBi delivers non-zero cross-window
    write gradients into (w_pk, w_pv, w_beta) while Control C2 (detach_write=True) keeps them zero,
    and save()/load() preserves S."""
    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5, delta_rank=8)
    d_cfg = DeltaPheromoneConfig(rank=8, decay=0.05, alpha=0.5)
    torch.manual_seed(31)
    w1 = torch.randint(0, 32, (2, 10))
    w2 = torch.randint(0, 32, (2, 10))

    m_p2 = build(cfg, tmp_path / "p2", capacity=2, seed=7, pheromone_streams=2, detach_write=False, delta_cfg=d_cfg)
    # Give w_po small non-zero init in test so step 2 has immediate non-zero dLoss/dS
    with torch.no_grad():
        m_p2.core.w_po.weight.fill_(0.05)
    m_p2.step(w1)
    info_p2 = m_p2.step(w2)
    assert info_p2["delta_write_grad_norm"] > 0.0
    assert m_p2.cache.peak_resident <= 2

    m_p2.save(tmp_path / "p2")
    reloaded = load(tmp_path / "p2", capacity=2)
    assert reloaded.delta_pheromone is not None
    assert torch.allclose(reloaded.delta_pheromone.S, m_p2.delta_pheromone.S.detach())

    m_c2 = build(cfg, None, capacity=2, seed=7, pheromone_streams=2, detach_write=True, delta_cfg=d_cfg)
    with torch.no_grad():
        m_c2.core.w_po.weight.fill_(0.05)
    m_c2.step(w1)
    info_c2 = m_c2.step(w2)
    assert info_c2["delta_write_grad_norm"] == 0.0


def test_stream_centering_eliminates_global_bias_and_contrastive_margin_flows():
    """Stream-centered S guarantees mean_b(S[b]) == 0 (preventing story-invariant global bias)
    and contrastive shuffled-stream margin delivers gradients into (w_pk, w_pv, w_beta)."""
    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5, delta_rank=8)
    d_cfg = DeltaPheromoneConfig(rank=8, decay=0.05, alpha=0.5, center_streams=True)
    m = build(cfg, None, capacity=2, seed=7, pheromone_streams=4, delta_cfg=d_cfg, delta_contrastive=0.25)
    torch.manual_seed(41)
    w1 = torch.randint(0, 32, (4, 10))
    w2 = torch.randint(0, 32, (4, 10))
    m.step(w1)
    # Cross-stream mean of S must be identically zero
    assert float(m.delta_pheromone.S.mean(dim=0).abs().max()) < 1e-6
    info = m.step(w2)
    assert info["delta_write_grad_norm"] > 0.0
