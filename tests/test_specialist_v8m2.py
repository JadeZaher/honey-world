"""Tests for Arm V8-M2: Specialist Tile Pack with attn_out_proj=True, muon8, quantized base, and bit-exact immutability."""
from __future__ import annotations

import hashlib
import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.infer import predict
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.pager import PackedSlabStore
from honey_world.tiles.specialist import mount_specialist_pack, save_specialist_pack, spawn_specialist_pack, unmount_specialist_pack


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_specialist_attn_out_proj_muon8_zero_base_drift(tmp_path) -> None:
    torch.manual_seed(7)
    base_dir = tmp_path / "base"
    pack_dir = tmp_path / "pack"
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=8, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
        chunk_size=16, max_active_tiles=2, diff_route=True, aux_free_balance=True,
        attn_out_proj=True, qk_norm=True,
    )
    base = build(cfg, base_dir, capacity=4, seed=7, packed_slab=True, quantized_adam=True)
    for i in range(8):
        base.cache.get(i)
        base.cache.dirty.add(i)
    with torch.no_grad():
        base.core.router_bias.fill_(0.5)
    base.save(base_dir)
    core_sha_before = _sha256(base_dir / "core.pt")
    slab_sha_before = _sha256(base_dir / "tiles.slab")

    x = torch.randint(32, 90, (2, 32), dtype=torch.long)
    with torch.no_grad():
        logits_before = predict(base, x)

    manifest = spawn_specialist_pack(base_dir, pack_dir, name="py-spec", n_specialist_tiles=4, jitter=1e-3, seed=7)
    assert manifest.n_specialist_tiles == 4

    # Verify spawned tile adam names include "o" (attn_out_proj=True).
    spec_store = PackedSlabStore(pack_dir)
    assert "o" in spec_store.load(0)["adam"]["names"]

    m = load(base_dir, capacity=4, l2_tiles=8, packed_slab=True)
    m.tile_opt = "muon8"
    m.quantized_adam = True
    m.grad_clip = 1.0
    spec_globs = mount_specialist_pack(m, pack_dir, freeze_base=True)
    assert len(spec_globs) == 4
    for _ in range(3):
        out = m.step(x)
        assert torch.isfinite(torch.tensor(out["loss"]))
    save_specialist_pack(m, pack_dir)

    # Confirm any updated specialist tile used muon8 (v is None on w_gate).
    spec_store2 = PackedSlabStore(pack_dir)
    found_muon = False
    for s_idx in range(4):
        st = spec_store2.load(s_idx)["adam"]
        assert "o" in st["names"]
        if "w_gate" in st:
            assert st["w_gate"][1] is None
            found_muon = True
    assert found_muon, "Expected at least one specialist tile updated by muon8"
    rb_spec = m.core.router_bias[spec_globs]
    assert float(rb_spec.mean().item()) > 0.40, f"Specialist router_bias lost parity with +0.50 base: {rb_spec.tolist()}"

    unmount_specialist_pack(m, save=False)
    with torch.no_grad():
        logits_after = predict(m, x)
    assert torch.allclose(logits_before, logits_after, atol=1e-6), (
        f"Base drift detected! max diff={(logits_before - logits_after).abs().max().item()}"
    )
    assert _sha256(base_dir / "core.pt") == core_sha_before
    assert _sha256(base_dir / "tiles.slab") == slab_sha_before
