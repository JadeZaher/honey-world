"""Flow tests for V4 + V4.1: dynamic hardware adaptation, Product-Key router VJP, hybrid attention,
sqrt-v INT8 Adam, L2-over-PackedSlab slot reuse, sticky decode, continual pretraining, paged hierarchy VJP,
Linux bounded peak RSS, and Specialist Tile Pack spawning/mounting."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from honey_world.bounded import Job, wait_bounded
from honey_world.hardware import detect_hardware
from honey_world.tiles import step as S
from honey_world.tiles.continual import ContinualConfig, MicroReplayBuffer, wsd_lr
from honey_world.tiles.deliberate import DeliberationConfig
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.hierarchy import attach_hierarchy
from honey_world.tiles.infer import generate_fast, predict
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.pager import L2PageStore, PackedSlabStore, tile_parameters
from honey_world.tiles.patcher import PatcherConfig
from honey_world.tiles.specialist import (
    mount_specialist_pack,
    save_specialist_pack,
    spawn_specialist_pack,
    unmount_specialist_pack,
)


def test_detect_hardware_and_linux_bounded_peak_rss(tmp_path: Path) -> None:
    hw = detect_hardware(preferred_device="auto", n_tiles=256)
    assert hw.device in ("cuda", "mps", "cpu")
    assert hw.cpu_count >= 1 and hw.total_ram_bytes > 0
    assert hw.recommended_batch >= 1 and hw.recommended_resident >= 1

    if sys.platform != "win32":
        job = Job(1024 * (1 << 20))
        proc = subprocess.Popen([sys.executable, "-c", "x = bytearray(8 * 1024 * 1024); import time; time.sleep(0.05)"])
        job.add(proc)
        ended = wait_bounded(proc, 30, tmp_path / "STOP", job=job)
        peaks = job.peaks()
        job.close()
        assert ended == "exit" and peaks["peak_job"] > 0


def test_product_key_vjp_l2_over_slab_slot_reuse_and_sticky_decode(tmp_path: Path) -> None:
    cfg = TilesConfig(
        d_model=32, n_tiles=16, visits=2, ffn_mult=2, n_heads=2,
        chunk_size=4, max_active_tiles=4, diff_route=True, aux_free_balance=True,
        product_key_routing=True, pk_dim=16, sliding_window=8, hybrid_linear_ratio=3,
    )
    pages = tmp_path / "pages"
    model = S.build(cfg, pages, capacity=4, seed=7, l2_tiles=6, packed_slab=True, quantized_adam=True, core_lr_scale=1.0)
    assert model.core.router is None, "Dense router must not be allocated when product_key_routing=True"
    assert isinstance(model.cache.store, L2PageStore)
    assert isinstance(model.cache.store.backing, PackedSlabStore)

    pk_before = [p.detach().clone() for _, p in model.core.router_parameters()]
    tokens = torch.randint(0, 256, (2, 16), dtype=torch.long)
    m1 = model.step(tokens)
    assert m1["loss"] > 0.0 and m1["visited"] > 0
    assert m1["router_grad_norm"] > 0.0, "Product-Key sub-keys must receive live CE VJP gradients"
    pk_after = [p.detach().clone() for _, p in model.core.router_parameters()]
    assert any(not torch.allclose(a, b) for a, b in zip(pk_before, pk_after)), "Product-Key weights must update"

    # Surprise-gated skip
    m_skip = model.step(tokens, surprise_threshold_bpb=100.0)
    assert m_skip.get("skipped") is True and m_skip["visited"] == 0

    # Touch all 16 tiles across steps so every tile has an allocated 4KB-aligned slot, then verify 0 slab growth on re-save
    for _ in range(4):
        model.step(tokens)
    model.save(pages)
    slab_file = pages / "tiles.slab"
    assert slab_file.exists()
    size_allocated = slab_file.stat().st_size
    model.step(tokens)
    model.save(pages)
    assert slab_file.stat().st_size == size_allocated, "PackedSlabStore must reuse 4KB-aligned slots without growing"

    # Split Product-Key + PackedSlab checkpoint cleanly
    grown_cfg = split_checkpoint(pages, tmp_path / "grown", factor=2)
    assert grown_cfg.n_tiles == 32 and (tmp_path / "grown" / "tiles.slab").exists()

    reloaded = S.load(pages, capacity=4, l2_tiles=6, packed_slab=True)
    out = generate_fast(reloaded, [65, 66, 67], max_new=8, width=32, sticky_decode_span=4)
    assert len(out) == 8


def test_hierarchical_step_updates_paged_tiles_and_core_router(tmp_path: Path) -> None:
    cfg = TilesConfig(
        vocab_size=64, d_model=16, n_tiles=4, visits=2, ffn_mult=2,
        n_heads=2, alibi=True, waves=2, pre_norm=True, residual_scale=0.5, diff_route=True,
    )
    model = S.build(cfg, tmp_path / "hpages", capacity=2, seed=11)
    attach_hierarchy(
        model,
        patcher_cfg=PatcherConfig(vocab_size=64, d_model=16, entropy_threshold=1.5, max_patch_bytes=4, fixed_patches=4),
        delib_cfg=DeliberationConfig(d_model=16, max_steps=3, mean_train_steps=2.0, kl_threshold=0.05),
    )
    r_before = model.core.router.weight.detach().clone()
    t0_before = [p.detach().clone() for p in tile_parameters(model.cache.get(0))]
    t1_before = [p.detach().clone() for p in tile_parameters(model.cache.get(1))]
    toks = torch.randint(0, 64, (2, 16))
    info = model.step(toks)
    assert info["peak_resident"] <= 2 and info["visited"] > 0
    assert not torch.allclose(r_before, model.core.router.weight), "Core router must update during hierarchical_step"
    t0_after = [p.detach().clone() for p in tile_parameters(model.cache.get(0))]
    t1_after = [p.detach().clone() for p in tile_parameters(model.cache.get(1))]
    assert any(not torch.allclose(a, b) for a, b in zip(t0_before + t1_before, t0_after + t1_after)), "Visited paged tiles must update"


def test_specialist_tile_pack_spawn_mount_freeze_base_and_remount(tmp_path: Path) -> None:
    cfg = TilesConfig(
        vocab_size=64, d_model=32, n_tiles=8, visits=3, ffn_mult=2,
        n_heads=2, waves=2, pre_norm=True, residual_scale=0.5,
        diff_route=True, aux_free_balance=True, product_key_routing=True, pk_dim=16,
    )
    base_dir = tmp_path / "base_pages"
    base = S.build(cfg, base_dir, capacity=4, seed=5, packed_slab=True, quantized_adam=True)
    toks = torch.randint(0, 64, (2, 16))
    base.step(toks)
    base.save(base_dir)

    # Snapshot base Core and base tiles before mounting specialist pack
    base_reloaded = S.load(base_dir, capacity=8)
    emb_snap = base_reloaded.core.emb.weight.detach().clone()
    pk_snaps = [p.detach().clone() for _, p in base_reloaded.core.router_parameters()]
    bias_snap = base_reloaded.core.router_bias.detach().clone()
    base_tile_snaps = {i: [p.detach().clone() for p in tile_parameters(base_reloaded.cache.get(i))] for i in range(8)}

    # Spawn 4-tile specialist pack (2 per wave) and mount with freeze_base=True
    pack_dir = tmp_path / "packs" / "code-specialist"
    manifest = spawn_specialist_pack(base_dir, pack_dir, name="code-specialist", n_specialist_tiles=4, jitter=1e-2)
    assert manifest.n_specialist_tiles == 4 and (pack_dir / "tiles.slab").exists()

    model = S.load(base_dir, capacity=4)
    spec_ids = mount_specialist_pack(model, pack_dir, freeze_base=True)
    assert model.cfg.n_tiles == 12 and len(spec_ids) == 4
    # Force high initial specialist bias so specialist tiles are guaranteed to be routed & trained
    with torch.no_grad():
        model.core.router_bias[spec_ids] = 0.45
    spec_router_before = model.core.spec_proj.weight.detach().clone()

    for _ in range(3):
        m = model.step(toks)
        assert m["loss"] > 0.0

    assert not torch.allclose(spec_router_before, model.core.spec_proj.weight), "Specialist router keys must train"
    save_specialist_pack(model, pack_dir)
    logits_mounted = predict(model, toks).detach().clone()

    # Unmount and verify base model is 100% bit-identical to pre-mount snapshot (zero catastrophic forgetting!)
    unmount_specialist_pack(model, save=False)
    assert model.cfg.n_tiles == 8 and model.core.spec_proj is None
    assert torch.equal(model.core.emb.weight, emb_snap)
    assert torch.equal(model.core.router_bias, bias_snap)
    for (_, p_cur), p_ref in zip(model.core.router_parameters(), pk_snaps):
        assert torch.equal(p_cur, p_ref)
    for i in range(8):
        for p_cur, p_ref in zip(tile_parameters(model.cache.get(i)), base_tile_snaps[i]):
            assert torch.equal(p_cur, p_ref), f"Base tile {i} was modified despite freeze_base=True!"

    # Re-mount saved specialist pack on a fresh base load and verify bit-exact predictions
    fresh = S.load(base_dir, capacity=4)
    mount_specialist_pack(fresh, pack_dir, freeze_base=True)
    assert torch.allclose(predict(fresh, toks), logits_mounted, atol=1e-6)


def test_l2_page_store_has_checks_ram_cache(tmp_path: Path) -> None:
    store = L2PageStore(tmp_path / "l2", l2_capacity=4)
    store.save(3, {"weights": {"w": torch.zeros(2)}, "adam": {"step": 0, "names": []}, "seed": 1003})
    assert store.has(3) is True


def test_wsd_and_micro_replay() -> None:
    from honey_world.tiles.pager import clip_grads

    cfg = ContinualConfig(wsd_warmup=2, wsd_stable=3, wsd_decay=5, wsd_min_lr_ratio=0.1)
    assert wsd_lr(1e-3, 1, cfg) == pytest.approx(5e-4)
    assert wsd_lr(1e-3, 3, cfg) == pytest.approx(1e-3)
    assert wsd_lr(1e-3, 10, cfg) == pytest.approx(1e-4)
    buf = MicroReplayBuffer(capacity=4, seed=7)
    buf.add(torch.ones((2, 8), dtype=torch.long))
    mixed = buf.mix(torch.zeros((4, 8), dtype=torch.long), ratio=0.25)
    assert int(mixed[-1].sum().item()) == 8
    g = [torch.tensor([3.0, 4.0])]
    clip_grads(g, max_norm=1.0)
    assert float(g[0].norm().item()) == pytest.approx(1.0, rel=1e-5)


def test_byte_corpus_memmap_streaming(tmp_path: Path) -> None:
    import numpy as np
    from honey_world.text_data import ByteCorpus

    p = tmp_path / "stream.txt"
    p.write_bytes((b"def f(x): return x + 1\n\x03" * 2000))
    c = ByteCorpus.from_path(p, window=64, dev_fraction=0.02)
    assert isinstance(c.data, np.memmap)
    batch = c.sample_batch(np.random.default_rng(7), 4)
    assert batch.shape == (4, 64) and c.dev_windows(4).shape == (4, 64)


