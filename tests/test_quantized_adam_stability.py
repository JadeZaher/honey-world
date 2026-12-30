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
