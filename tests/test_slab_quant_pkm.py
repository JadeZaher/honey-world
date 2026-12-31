"""Tests for Arm V8-O2: native INT8/INT4 tile weight slabs, dense->Product-Key mitosis, and slab repack."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.grow import repack_slab_quantized, split_checkpoint
from honey_world.tiles.infer import predict
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.pager import dequantize_tile_weights, quantize_tile_weights


def _tensor_dict_bytes(d: dict) -> int:
    total = 0
    for v in d.values():
        if isinstance(v, dict):
            total += v["q"].numel() * v["q"].element_size() + v["s"].numel() * v["s"].element_size()
        elif isinstance(v, torch.Tensor):
            total += v.numel() * v.element_size()
    return total


def test_quantize_dequantize_int8_and_int4_accuracy_and_ratio() -> None:
    torch.manual_seed(0)
    w = {"w_gate.weight": torch.randn(256, 128) * 0.05, "norm.weight": torch.ones(128)}
    fp_bytes = _tensor_dict_bytes(w)

    q8 = quantize_tile_weights(w, bits=8)
    r8 = dequantize_tile_weights(q8)
    assert float((w["w_gate.weight"] - r8["w_gate.weight"]).abs().max().item()) < 1e-2
    assert fp_bytes / _tensor_dict_bytes(q8) >= 3.5

    q4 = quantize_tile_weights(w, bits=4)
    r4 = dequantize_tile_weights(q4)
    assert float((w["w_gate.weight"] - r4["w_gate.weight"]).abs().max().item()) < 0.15
    assert fp_bytes / _tensor_dict_bytes(q4) >= 6.0


def test_dense_to_pkm_int8_split_train_and_int4_repack(tmp_path) -> None:
    torch.manual_seed(7)
    src = tmp_path / "src"
    dst8 = tmp_path / "dst_pk64_int8"
    dst4 = tmp_path / "dst_pk64_int4"
    cfg = TilesConfig(
        vocab_size=257, d_model=64, n_tiles=16, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
        chunk_size=16, max_active_tiles=2, diff_route=True, aux_free_balance=True,
        attn_out_proj=True, qk_norm=True,
    )
    parent = build(cfg, src, capacity=4, seed=7, packed_slab=True, quantized_adam=True)
    for i in range(16):
        parent.cache.get(i)
        parent.cache.dirty.add(i)
    parent.save(src)
    src_bytes = (src / "tiles.slab").stat().st_size

    new_cfg = split_checkpoint(
        src, dst8, factor=4, jitter=1e-3, seed=7,
        cfg_overrides={"product_key_routing": True, "pk_dim": 32, "slab_bits": 8},
    )
    assert new_cfg.n_tiles == 64 and new_cfg.product_key_routing and new_cfg.slab_bits == 8
    rec = torch.load(dst8 / "core.pt", map_location="cpu", weights_only=True)
    assert "router.weight" not in rec["core"]
    for k in ("pk_q1.weight", "pk_k1.weight", "pk_q2.weight", "pk_k2.weight"):
        assert k in rec["core"]

    # 4× more tiles in INT8 should still be roughly <= 1.25× FP32 parent slab size (no optimizer yet).
    dst8_bytes = (dst8 / "tiles.slab").stat().st_size
    assert dst8_bytes < src_bytes * 1.5, f"INT8 4x slab unexpectedly large: {dst8_bytes} vs {src_bytes}"

    child = load(dst8, capacity=4, l2_tiles=8, packed_slab=True)
    child.tile_opt = "muon8"
    child.quantized_adam = True
    x = torch.randint(32, 90, (2, 32), dtype=torch.long)
    with torch.no_grad():
        logits = predict(child, x)
    assert torch.isfinite(logits).all()

    out = child.step(x)
    assert torch.isfinite(torch.tensor(out["loss"]))
    child.save(dst8)

    stats4 = repack_slab_quantized(dst8, dst4, slab_bits=4)
    assert stats4["tiles_repacked"] == 64
    dst8_after_bytes = (dst8 / "tiles.slab").stat().st_size
    dst4_bytes = stats4["slab_bytes"]
    assert dst4_bytes * 1.6 < dst8_after_bytes, f"Expected INT4 inference slab much smaller: {dst4_bytes} vs {dst8_after_bytes}"
    inf_m = load(dst4, capacity=4, l2_tiles=8, packed_slab=True)
    with torch.no_grad():
        y4 = predict(inf_m, x)
    assert torch.isfinite(y4).all()
