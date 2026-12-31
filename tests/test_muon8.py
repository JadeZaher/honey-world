"""Tests for Arm V8-O1: 8-bit paged per-tile Muon optimizer (single INT8 momentum buffer + Newton-Schulz)."""
from __future__ import annotations

import torch

from honey_world.tiles.checkpoint import build, load
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.pager import adam_step, fresh_state, muon_step, newton_schulz_5


def test_newton_schulz_5_orthogonalizes_shapes() -> None:
    torch.manual_seed(0)
    for shape in ((64, 64), (128, 32), (32, 128)):
        g = torch.randn(*shape)
        x = newton_schulz_5(g, steps=5)
        assert x.shape == shape and x.isfinite().all()
        sv = torch.linalg.svdvals(x)
        # Quintic NS maps well-conditioned singular values into ~[0.68, 1.15] (semi-orthogonal).
        assert 0.65 < float(sv.median().item()) < 1.25, f"shape={shape} median sv={sv.median().item()}"
        assert float(sv.max().item()) < 1.35, f"shape={shape} max sv={sv.max().item()}"
        if shape[0] != shape[1]:
            assert float(sv.min().item()) > 0.45, f"shape={shape} min sv={sv.min().item()}"


def test_muon8_drops_v_buffer_and_halves_optimizer_bytes() -> None:
    torch.manual_seed(1)
    p_m = torch.randn(128, 64)
    p_a = p_m.clone()
    n_m = torch.ones(64)
    n_a = n_m.clone()
    g_m = torch.randn(128, 64) * 1e-2
    g_n = torch.randn(64) * 1e-2
    st_m = {"step": 0, "names": ["w", "norm"]}
    st_a = {"step": 0, "names": ["w", "norm"]}

    muon_step([p_m, n_m], [g_m.clone(), g_n.clone()], st_m, lr=1.5e-3, weight_decay=0.01, quantized=True)
    adam_step([p_a, n_a], [g_m.clone(), g_n.clone()], st_a, lr=1.5e-3, weight_decay=0.01, quantized=True)

    # 2D matrix stores ONLY m (v is None); 1D norm still uses AdamW (m, v).
    assert st_m["w"][1] is None
    assert st_m["norm"][1] is not None
    assert st_a["w"][1] is not None

    def _entry_bytes(entry) -> int:
        if entry is None:
            return 0
        if isinstance(entry, tuple):
            return entry[0].numel() * entry[0].element_size() + (entry[1].numel() * entry[1].element_size() if isinstance(entry[1], torch.Tensor) else 0)
        return entry.numel() * entry.element_size()

    muon_bytes = sum(_entry_bytes(e) for e in st_m["w"])
    adam_bytes = sum(_entry_bytes(e) for e in st_a["w"])
    assert muon_bytes <= adam_bytes * 0.55, f"Expected ~50% savings: muon={muon_bytes} adam={adam_bytes}"
    assert p_m.isfinite().all() and n_m.isfinite().all()


def test_muon8_tiled_model_step_save_load_roundtrip(tmp_path) -> None:
    cfg = TilesConfig(
        vocab_size=257, d_model=32, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
        alibi=True, waves=4, pre_norm=True, residual_scale=0.25,
        attn_out_proj=True, qk_norm=True,
    )
    pages = tmp_path / "pages"
    model = build(cfg, pages, capacity=2, seed=7, packed_slab=True, quantized_adam=True)
    model.tile_opt = "muon8"
    x = torch.randint(32, 90, (2, 32), dtype=torch.long)
    out0 = model.step(x)
    out1 = model.step(x)
    assert out1["loss"] < out0["loss"] or out1["loss"] < 10.0
    assert model.cache.resident_bytes() > 0
    model.save(pages)

    reloaded = load(pages, capacity=2, packed_slab=True)
    reloaded.tile_opt = "muon8"
    reloaded.quantized_adam = True
    t0 = reloaded.cache.get(0)
    assert t0 is not None
    assert reloaded.cache.adam[0]["w_gate"][1] is None
    assert reloaded.cache.adam[0]["norm"][1] is not None
    out2 = reloaded.step(x)
    assert torch.isfinite(torch.tensor(out2["loss"]))
