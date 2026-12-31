"""Regression tests for quantized_adam FP16-scale underflow and zero-v step explosions."""
from __future__ import annotations

import torch

from honey_world.tiles.pager import _dequantize_int8, _quantize_int8, _quantize_v_int8, adam_step


def test_quantize_v_int8_preserves_tiny_fp32_scales_and_nonzero_floor() -> None:
    # Row 0: small grad -> sqrt(v)/127 ~ 2e-8 (previously underflowed to -0.0 in FP16!).
    # Row 1: one large entry + one tiny positive entry (previously rounded to q=0!).
    v = torch.tensor([
        [9.0e-12, 4.0e-12, 1.0e-12, 1.0e-14],
        [1.0e-2, 1.0e-10, 0.0, 4.0e-12],
    ], dtype=torch.float32)
    q, sc = _quantize_v_int8(v)
    assert sc.dtype == torch.float32
    assert bool((sc < 0).all().item())
    v_dq = _dequantize_int8(q, sc, torch.float32)
    assert bool((v_dq[v > 0] > 0).all().item()), "No nonzero second moment may collapse to 0"
    assert float(v_dq[1, 2].item()) == 0.0

    m = torch.tensor([[3.0e-5, 1.0e-5, 1.0e-5, 1.0e-5], [1.0e-2, 1.0e-6, 0.0, 1.0e-6]])
    mq, msc = _quantize_int8(m)
    assert msc.dtype == torch.float32
    assert _dequantize_int8(mq, msc, torch.float32).isfinite().all()


def test_quantized_adam_step_remains_bounded_on_tiny_rows() -> None:
    torch.manual_seed(0)
    p = torch.zeros(4, 8, dtype=torch.float32)
    g = torch.zeros(4, 8, dtype=torch.float32)
    # Tiny gradient that yields sqrt(v)/127 < FP16 subnormal min (5.96e-8).
    g[0] = 3.0e-6
    g[1, 0] = 1.0e-1
    g[1, 1:] = 3.0e-6
    state = {"step": 0, "names": ["w"]}
    lr = 1.5e-3
    for _ in range(50):
        adam_step([p], [g.clone()], state, lr=lr, weight_decay=0.0, quantized=True)
    # In exact Adam with constant g, |p| <= 50 * lr = 0.075 (with small quantization slack).
    assert float(p.abs().max().item()) < 0.25, f"Exploded quantized Adam weight: max={p.abs().max().item()}"


def test_split_checkpoint_dense_to_sparse_zero_shift(tmp_path) -> None:
    from honey_world.tiles.checkpoint import build, load
    from honey_world.tiles.grow import split_checkpoint
    from honey_world.tiles.infer import predict
    from honey_world.tiles.model import TilesConfig

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=4, pre_norm=True, residual_scale=0.25, chunk_size=0,
        max_active_tiles=0, diff_route=False, aux_free_balance=False,
        attn_out_proj=True, qk_norm=True,
    )
    parent = build(cfg, src, capacity=4, seed=7, packed_slab=True, quantized_adam=True)
    # Persist all 4 tiles to the slab so split_checkpoint has saved parent tiles to clone.
    for i in range(4):
        parent.cache.get(i)
        parent.cache.dirty.add(i)
    parent.save(src)
    x = torch.tensor([[65, 66, 67, 68, 69, 70, 71, 72]], dtype=torch.long)
    with torch.no_grad():
        y_parent = predict(parent, x)

    new_cfg = split_checkpoint(
        src, dst, factor=4, jitter=0.0, seed=7,
        cfg_overrides={"chunk_size": 32, "max_active_tiles": 2, "diff_route": True, "aux_free_balance": True},
    )
    assert new_cfg.n_tiles == 16 and new_cfg.chunk_size == 32 and new_cfg.max_active_tiles == 2
    assert new_cfg.diff_route is True and new_cfg.aux_free_balance is True
    child = load(dst, capacity=8, l2_tiles=16, packed_slab=True)
    assert child.core.router_bias is not None and child.core.router_bias.numel() == 16
    with torch.no_grad():
        y_child = predict(child, x)
    assert torch.isfinite(y_child).all()
    assert torch.allclose(y_parent, y_child, atol=1e-5), f"max diff={(y_parent - y_child).abs().max().item()}"
