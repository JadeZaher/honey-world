"""Tests for Arm V8-C1: H-Net differentiable cosine-similarity dynamic chunking."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.hierarchy import attach_hierarchy, hierarchical_predict, hierarchical_step
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.patcher import EntropyBytePatcher, PatcherConfig


def test_hnet_strict_zero_future_leakage() -> None:
    torch.manual_seed(0)
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=2, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        attn_out_proj=True, qk_norm=True,
    )
    model = build(cfg, None, capacity=2, seed=7)
    attach_hierarchy(
        model,
        patcher_cfg=PatcherConfig(
            vocab_size=257, d_model=32, max_patch_bytes=8, fixed_patches=16,
            hnet_mode=True, target_ratio=4.0, ratio_loss_weight=0.03,
        ),
    )
    x_a = torch.randint(32, 96, (1, 64), dtype=torch.long)
    x_b = x_a.clone()
    x_b[:, 32:] = torch.randint(32, 96, (1, 32), dtype=torch.long)
    with torch.no_grad():
        la, _ = hierarchical_predict(model, x_a)
        lb, _ = hierarchical_predict(model, x_b)
    assert torch.allclose(la[:, :32], lb[:, :32], atol=1e-5), (
        f"Future leakage detected! max diff={(la[:, :32] - lb[:, :32]).abs().max().item()}"
    )


def test_hnet_router_gradients_and_ratio_loss_direction() -> None:
    torch.manual_seed(1)
    p = EntropyBytePatcher(PatcherConfig(vocab_size=257, d_model=16, max_patch_bytes=8, fixed_patches=8, hnet_mode=True, target_ratio=4.0, ratio_loss_weight=0.1))
    # Too many boundaries (F = 0.5 > 1/4 = 0.25) -> gradient w.r.t. g=p.mean() must be POSITIVE (pushing p down).
    probs = torch.full((1, 16), 0.5, requires_grad=True)
    loss_high, ratio_high = p.ratio_loss(probs, [[0, 2, 4, 6, 8, 10, 12, 14]])
    loss_high.backward()
    assert float(probs.grad.mean().item()) > 0.0 and ratio_high == 2.0

    # Too few boundaries (F = 0.125 < 0.25) -> gradient w.r.t. g=p.mean() must be NEGATIVE (pushing p up).
    probs2 = torch.full((1, 16), 0.5, requires_grad=True)
    loss_low, ratio_low = p.ratio_loss(probs2, [[0, 8]])
    loss_low.backward()
    assert float(probs2.grad.mean().item()) < 0.0 and ratio_low == 8.0


def test_hnet_hierarchical_step_muon8_and_roundtrip(tmp_path) -> None:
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
        patcher_cfg=PatcherConfig(
            vocab_size=257, d_model=32, max_patch_bytes=8, fixed_patches=16,
            hnet_mode=True, target_ratio=4.0, ratio_loss_weight=0.03,
        ),
    )
    x = torch.randint(32, 90, (2, 64), dtype=torch.long)
    out = hierarchical_step(model, x)
    assert out["compression_ratio"] >= 1.0
    assert model.patcher is not None
    for name, param in (
        ("q_route", model.patcher.q_route.weight),
        ("k_route", model.patcher.k_route.weight),
        ("route_bias", model.patcher.route_bias),
        ("cross_proj", model.patcher.cross_proj.weight),
    ):
        assert param.grad is not None and param.grad.isfinite().all()
        assert float(param.grad.abs().sum().item()) > 0.0, f"zero grad on {name}"
    assert model.cache.adam[0]["w_gate"][1] is None
    assert model.cache.adam[0]["norm"][1] is not None

    model.save(pages)
    reloaded = load(pages, capacity=2, packed_slab=True)
    assert reloaded.patcher is not None and reloaded.patcher.cfg.hnet_mode is True
    assert torch.allclose(reloaded.patcher.q_route.weight, model.patcher.q_route.weight)
    with torch.no_grad():
        y1, _ = hierarchical_predict(model, x[:1])
        y2, _ = hierarchical_predict(reloaded, x[:1])
    assert torch.allclose(y1, y2, atol=1e-5)
