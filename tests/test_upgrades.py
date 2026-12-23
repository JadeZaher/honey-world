"""Flow tests for dynamic hardware adaptation, Product-Key routing, hybrid attention, 8-bit Adam, packed slabs, sticky decode, and continual pretraining."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from honey_world.hardware import detect_hardware
from honey_world.tiles import step as S
from honey_world.tiles.continual import ContinualConfig, MicroReplayBuffer, wsd_lr
from honey_world.tiles.infer import generate_fast
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.pager import L2PageStore, PackedSlabStore


def test_detect_hardware_returns_valid_profile() -> None:
    hw = detect_hardware(preferred_device="auto", n_tiles=256)
    assert hw.device in ("cuda", "mps", "cpu")
    assert hw.cpu_count >= 1
    assert hw.total_ram_bytes > 0
    assert hw.recommended_batch >= 1
    assert hw.recommended_resident >= 1


def test_product_key_hybrid_quantized_slab_and_sticky_decode(tmp_path: Path) -> None:
    cfg = TilesConfig(
        d_model=32, n_tiles=16, visits=2, ffn_mult=2, n_heads=2,
        chunk_size=4, max_active_tiles=4, diff_route=True, aux_free_balance=True,
        product_key_routing=True, pk_dim=16, sliding_window=8, hybrid_linear_ratio=3,
    )
    model = S.build(cfg, tmp_path / "pages", capacity=4, seed=7, packed_slab=True, quantized_adam=True, core_lr_scale=0.1)
    assert isinstance(model.cache.store, PackedSlabStore)
    tokens = torch.randint(0, 256, (2, 16), dtype=torch.long)
    m1 = model.step(tokens)
    assert m1["loss"] > 0.0 and m1["visited"] > 0
    # Surprise-gated skip when threshold is very high
    m_skip = model.step(tokens, surprise_threshold_bpb=100.0)
    assert m_skip.get("skipped") is True and m_skip["visited"] == 0
    model.save(tmp_path / "pages")
    assert (tmp_path / "pages" / "tiles.slab").exists()
    reloaded = S.load(tmp_path / "pages", capacity=4)
    out = generate_fast(reloaded, [65, 66, 67], max_new=8, width=32, sticky_decode_span=4)
    assert len(out) == 8


def test_l2_page_store_has_checks_ram_cache(tmp_path: Path) -> None:
    store = L2PageStore(tmp_path / "l2", l2_capacity=4)
    store.save(3, {"weights": {"w": torch.zeros(2)}, "adam": {"step": 0, "names": []}, "seed": 1003})
    assert store.has(3) is True


def test_wsd_and_micro_replay() -> None:
    cfg = ContinualConfig(wsd_warmup=2, wsd_stable=3, wsd_decay=5, wsd_min_lr_ratio=0.1)
    assert wsd_lr(1e-3, 1, cfg) == pytest.approx(5e-4)
    assert wsd_lr(1e-3, 3, cfg) == pytest.approx(1e-3)
    assert wsd_lr(1e-3, 10, cfg) == pytest.approx(1e-4)
    buf = MicroReplayBuffer(capacity=4, seed=7)
    buf.add(torch.ones((2, 8), dtype=torch.long))
    mixed = buf.mix(torch.zeros((4, 8), dtype=torch.long), ratio=0.25)
    assert int(mixed[-1].sum().item()) == 8
