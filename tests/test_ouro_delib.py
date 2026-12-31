"""Tests for Arm V8-D1: Ouro entropy-regularized looped latent waves + muon8 in hierarchy + zero-centered router_bias."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.deliberate import DeliberationConfig, DeliberationController
from honey_world.tiles.hierarchy import attach_hierarchy, hierarchical_predict, hierarchical_step
from honey_world.tiles.model import TilesConfig


def test_ouro_exit_probs_and_entropy_regularization() -> None:
    torch.manual_seed(0)
    ctrl = DeliberationController(DeliberationConfig(d_model=16, max_steps=3, ouro_mode=True, ouro_beta=0.1))
    zs = [torch.randn(2, 5, 16, requires_grad=True) for _ in range(3)]
    q = ctrl.ouro_exit_probs(zs)
    assert q.shape == (2, 5, 3)
    assert torch.allclose(q.sum(dim=-1), torch.ones(2, 5), atol=1e-5)

    logits = [torch.randn(2, 5, 32, requires_grad=True) for _ in range(3)]
    toks = torch.randint(0, 32, (2, 5))
    total, exp_ce, mean_depth = ctrl.ouro_loss(logits, q, toks)
    assert 1.0 <= mean_depth <= 3.0
    total.backward()
    # Gradients must reach exit_head, all non-terminal z states (terminal exits with survival prob), and all logits.
    assert ctrl.exit_head.weight.grad is not None and float(ctrl.exit_head.weight.grad.abs().sum()) > 0.0
    for i, zl in enumerate(zs[:-1]):
        assert zl.grad is not None and float(zl.grad.abs().sum()) > 0.0, f"missing exit grad at step {i}"
    for i, lg in enumerate(logits):
        assert lg.grad is not None and float(lg.grad.abs().sum()) > 0.0, f"missing logit grad at step {i}"
    assert exp_ce.isfinite()


def test_ouro_extrapolates_past_max_steps() -> None:
    torch.manual_seed(1)
    ctrl = DeliberationController(DeliberationConfig(d_model=16, max_steps=3, ouro_mode=True))
    z0 = torch.randn(1, 4, 16)
    calls = {"n": 0}

    def wave_fn(z: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return 0.1 * z

    def readout_fn(z: torch.Tensor) -> torch.Tensor:
        return torch.zeros(z.size(0), z.size(1), 32)

    _, _, steps = ctrl.rollout(z0, wave_fn, readout_fn, fixed_steps=4)
    assert steps == 4 and calls["n"] == 4


def test_ouro_hierarchical_step_muon8_and_roundtrip(tmp_path) -> None:
    torch.manual_seed(2)
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=2, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        attn_out_proj=True, qk_norm=True,
    )
    pages = tmp_path / "pages"
    model = build(cfg, pages, capacity=2, seed=7, packed_slab=True, quantized_adam=True)
    model.tile_opt = "muon8"
    attach_hierarchy(
        model,
        delib_cfg=DeliberationConfig(d_model=32, max_steps=3, ouro_mode=True, ouro_beta=0.05),
    )
    x = torch.randint(32, 90, (2, 16), dtype=torch.long)
    out = hierarchical_step(model, x)
    assert out["delib_steps"] == 3
    assert 1.0 <= out["mean_depth"] <= 3.0
    assert model.deliberation is not None
    assert model.deliberation.exit_head.weight.grad is not None
    assert model.cache.adam[0]["w_gate"][1] is None, "muon8 must drop v buffer inside hierarchy"
    assert model.cache.adam[0]["norm"][1] is not None

    model.save(pages)
    reloaded = load(pages, capacity=2, packed_slab=True)
    assert reloaded.deliberation is not None
    assert reloaded.deliberation.cfg.ouro_mode is True
    assert torch.allclose(reloaded.deliberation.exit_head.weight, model.deliberation.exit_head.weight)
    logits_adapt, steps_adapt = hierarchical_predict(reloaded, x[:, :8])
    assert logits_adapt.shape == (2, 8, 257) and 1 <= steps_adapt <= 3
    logits_extrap, steps_extrap = hierarchical_predict(reloaded, x[:, :8], fixed_steps=4)
    assert logits_extrap.shape == (2, 8, 257) and steps_extrap == 4
