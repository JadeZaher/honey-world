"""Flow tests for Tiled-MoE Upcycling: Day-0 trunk identity, multi-pack co-mounting, PackedSlab persistence, and zero base drift."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from honey_world.tiles.pager import _unpack_moment
from honey_world.tiles.upcycle import (
    ProductKeyTileRouter,
    UpcycledTiledCoder,
    init_upcycle_pack,
    quantize_frozen_trunk,
    run_continual_train,
)


class _TinyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.1 * torch.tanh(self.q_proj(x) + self.v_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn(x)


class _TinyTrunk(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def test_upcycle_day0_identity_multipack_and_zero_base_drift(tmp_path: Path) -> None:
    torch.manual_seed(7)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    base_logits = trunk(toks).detach().clone()

    coder = UpcycledTiledCoder(trunk)
    p1 = tmp_path / "pack_py"
    p2 = tmp_path / "pack_sql"
    init_upcycle_pack(p1, "pack_py", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=4, top_k=2)
    init_upcycle_pack(p2, "pack_sql", "tiny", d_model=32, d_ff=64, hook_layers=(2, 3), tiles_per_layer=4, top_k=2)

    coder.mount_pack(p1, resident_tiles=4, l2_tiles=8)
    coder.mount_pack(p2, resident_tiles=4, l2_tiles=8)
    assert len(coder.packs) == 2

    # Day-0 exact identity: zero-initialized w_down leaves frozen trunk logits bit-identical
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)

    # Continual learning updates specialist FFN tiles & routers via per-row INT8 Adam inside PackedSlabStore
    loss_0 = coder.train_step(toks, lr=5e-3)["loss"]
    for _ in range(5):
        m = coder.train_step(toks, lr=5e-3)
    assert m["loss"] < loss_0 and m["updated_tiles"] > 0 and m["peak_resident"] <= 4

    coder.reset_memory()
    with torch.no_grad():
        trained_logits = coder.trunk(toks).detach().clone()
    assert not torch.allclose(trained_logits, base_logits, atol=1e-4)

    # Save & unmount: base trunk must remain 100% bit-identical to Day-0!
    coder.unmount_all(save=True)
    assert (p1 / "tiles.slab").exists() and (p2 / "tiles.slab").exists()
    with torch.no_grad():
        assert torch.equal(coder.trunk(toks), base_logits)

    # Re-mount both saved packs (including Q/V LoRA + Householder fast-weight weights) and verify exact reload
    coder.mount_pack(p1, resident_tiles=4, l2_tiles=8)
    coder.mount_pack(p2, resident_tiles=4, l2_tiles=8)
    assert len(coder.packs[0].qv_adapters) == 4  # 2 layers x (q, v)
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), trained_logits, atol=1e-6)


def test_spawn_tiles_preserves_slab_ids_day0_logits_and_trains_expanded_pool(tmp_path: Path) -> None:
    torch.manual_seed(11)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    base_logits = trunk(toks).detach().clone()

    # 1. Newly spawned zero-init tiles preserve exact Day-0 logits even when actively routed (top_k=4 > old_k=2)
    coder = UpcycledTiledCoder(trunk)
    p_day0 = tmp_path / "pack_day0"
    init_upcycle_pack(p_day0, "pack_day0", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=2, top_k=4)
    pack0 = coder.mount_pack(p_day0, resident_tiles=4, l2_tiles=8)
    assert pack0.spawn_tiles(extra_per_layer=2, jitter=1e-3, seed=7) == 4
    assert pack0.cfg.tiles_per_layer == 4
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)
    coder.unmount_all(save=False)

    # 2. Trained tiles flushed to PackedSlabStore suffer zero ID collision across layers after spawn_tiles()
    p_grow = tmp_path / "pack_grow"
    init_upcycle_pack(p_grow, "pack_grow", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=2, top_k=2)
    pack = coder.mount_pack(p_grow, resident_tiles=4, l2_tiles=8)
    for _ in range(4):
        coder.train_step(toks, lr=5e-3)

    # Snapshot trained weights, router rows, and quantized INT8 router Adam moments, then flush to PackedSlabStore
    saved_w_down: dict[tuple[int, int], torch.Tensor] = {}
    for l in (1, 3):
        for k in range(2):
            tid = pack.tile_id(l, k)
            saved_w_down[(l, k)] = pack.cache.get(tid).w_down.weight.detach().clone()
            assert torch.count_nonzero(saved_w_down[(l, k)]) > 0
    old_routers = {l: pack.routers[str(l)].weight.detach().clone() for l in (1, 3)}
    old_m = {l: _unpack_moment(pack.router_adam[str(l)]["w"][0], torch.float32).clone() for l in (1, 3)}
    old_v = {l: _unpack_moment(pack.router_adam[str(l)]["w"][1], torch.float32).clone() for l in (1, 3)}
    pack.cache.flush()
    assert len(pack.cache.tiles) == 0 and (p_grow / "tiles.slab").exists()

    # Dynamically expand 2 -> 4 tiles/layer
    assert pack.spawn_tiles(extra_per_layer=2, jitter=1e-3, seed=19) == 4
    assert pack.cfg.tiles_per_layer == 4
    probe_x = torch.randn(4, 32)
    for l in (1, 3):
        rw = pack.routers[str(l)].weight.detach()
        assert rw.shape == (4, 32) and torch.equal(rw[:2], old_routers[l])
        m_new = _unpack_moment(pack.router_adam[str(l)]["w"][0], torch.float32)
        v_new = _unpack_moment(pack.router_adam[str(l)]["w"][1], torch.float32)
        assert torch.equal(m_new[:2], old_m[l]) and torch.count_nonzero(m_new[2:]) == 0
        assert torch.equal(v_new[:2], old_v[l]) and torch.count_nonzero(v_new[2:]) == 0

        # Existing tiles reload from PackedSlabStore with zero ID collision (including layer 3 at pos=1!)
        for k in range(2):
            reloaded = pack.cache.get(pack.tile_id(l, k))
            assert torch.equal(reloaded.w_down.weight, saved_w_down[(l, k)])
        # Newly spawned tiles (k=2, 3) are zero-init at Day-0 (exact zero delta before training)
        for k in (2, 3):
            spawned_tile = pack.cache.get(pack.tile_id(l, k))
            assert torch.count_nonzero(spawned_tile.w_down.weight) == 0
            with torch.no_grad():
                assert torch.count_nonzero(spawned_tile(probe_x)) == 0

    # 3. Immediate continual training on the expanded 4-tiles/layer pool + clean slab reload
    summary = run_continual_train(coder, toks.reshape(1, -1), steps=8, seq_len=32, lr=5e-3, auto_spawn=0, seed=5)
    assert summary["final_loss"] < summary["initial_loss"]
    assert any(
        torch.count_nonzero(pack.cache.get(pack.tile_id(l, k)).w_down.weight) > 0
        for l in (1, 3) for k in (2, 3)
    )
    coder.reset_memory()
    with torch.no_grad():
        expanded_logits = coder.trunk(toks).detach().clone()
    coder.unmount_all(save=True)
    remounted = coder.mount_pack(p_grow, resident_tiles=4, l2_tiles=8)
    assert remounted.cfg.tiles_per_layer == 4
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), expanded_logits, atol=1e-6)


def test_ingest_long_context_auto_spawn_and_householder_memory(tmp_path: Path) -> None:
    torch.manual_seed(23)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    coder = UpcycledTiledCoder(trunk)
    p_mem = tmp_path / "pack_mem"
    init_upcycle_pack(
        p_mem, "pack_mem", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=2, top_k=2, mem_rank=16,
    )
    # Use tight resident_tiles=3 to exercise fast_S preservation across LRU evictions during streaming
    pack = coder.mount_pack(p_mem, resident_tiles=3, l2_tiles=8)

    long_seq = torch.randint(0, 64, (1, 72))  # 72 > window=16 -> 8 overlapping chunks at stride=8
    stats = coder.ingest_long_context(long_seq, window=16, stride=8, auto_spawn_every_chunks=2)
    assert stats["tokens"] == 72
    assert stats["chunks"] == 8
    assert stats["spawn_events"] == 4
    assert pack.cfg.tiles_per_layer == 10 and stats["tiles_per_layer"] == [10]
    assert stats["active_memory_tiles"] > 0 and stats["mean_s_norm"] > 0.0

    all_s = [s for s in pack.cache.fast_S.values()] + [t.S for t in pack.cache.tiles.values() if t.S is not None]
    assert any(torch.isfinite(s).all() and float(s.norm().item()) > 0.0 for s in all_s)

    coder.reset_memory()
    assert len(pack.cache.fast_S) == 0
    assert all(float(t.S.norm().item()) == 0.0 for t in pack.cache.tiles.values() if t.S is not None)


def test_surprise_gated_continual_train_skips_and_preserves_weights(tmp_path: Path) -> None:
    torch.manual_seed(31)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (1, 32))

    # 1. With surprise_gate=10.0, steps > 2 are skipped and tile/router weights remain unchanged on skipped steps
    coder_gated = UpcycledTiledCoder(trunk)
    p_gated = tmp_path / "pack_gated"
    init_upcycle_pack(p_gated, "pack_gated", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=2, top_k=2)
    pack_g = coder_gated.mount_pack(p_gated, resident_tiles=4, l2_tiles=8)

    summary_g = run_continual_train(coder_gated, toks, steps=6, seq_len=32, lr=5e-3, seed=5, surprise_gate=10.0)
    assert summary_g["skipped_steps"] == 4  # steps 1-2 warm up EMA, steps 3-6 skipped

    # Verify a directly skipped train_step leaves tile and router weights bit-identical
    w_before = {tid: pack_g.cache.get(tid).w_down.weight.detach().clone() for tid in (pack_g.tile_id(1, 0), pack_g.tile_id(3, 0))}
    r_before = {l: pack_g.routers[str(l)].weight.detach().clone() for l in (1, 3)}
    step_m = coder_gated.train_step(toks, lr=5e-3, surprise_threshold=100.0)
    assert step_m["skipped"] is True and step_m["updated_tiles"] == 0
    for tid, wb in w_before.items():
        assert torch.equal(pack_g.cache.get(tid).w_down.weight, wb)
    for l, rb in r_before.items():
        assert torch.equal(pack_g.routers[str(l)].weight, rb)
    coder_gated.unmount_all(save=False)

    # 2. With surprise_gate=0.0 (disabled), all steps train normally and loss drops
    coder_open = UpcycledTiledCoder(trunk)
    p_open = tmp_path / "pack_open"
    init_upcycle_pack(p_open, "pack_open", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=2, top_k=2)
    coder_open.mount_pack(p_open, resident_tiles=4, l2_tiles=8)
    summary_o = run_continual_train(coder_open, toks, steps=6, seq_len=32, lr=5e-3, seed=5, surprise_gate=0.0)
    assert summary_o["skipped_steps"] == 0
    assert summary_o["final_loss"] < summary_o["initial_loss"]


def test_pack_gate_day0_identity_training_persistence_and_legacy_fallback(tmp_path: Path) -> None:
    torch.manual_seed(41)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    base_logits = trunk(toks).detach().clone()

    coder = UpcycledTiledCoder(trunk)
    p_dir = tmp_path / "pack_gate_test"
    init_upcycle_pack(p_dir, "pack_gate_test", "tiny", d_model=32, d_ff=64, hook_layers=(1, 3), tiles_per_layer=2, top_k=2)
    pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)

    # 1. Day-0 identity holds with pack_gates initialized to w=0, b=2.0
    for l in (1, 3):
        g_mod = pack.pack_gates[str(l)]
        assert torch.count_nonzero(g_mod.weight) == 0
        assert torch.allclose(g_mod.bias, torch.tensor([2.0]))
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)

    # 2. Training updates pack_gates (non-zero gradients once FFN tiles become non-zero after step 1)
    for _ in range(4):
        coder.train_step(toks, lr=5e-3)
    trained_gates = {
        l: (pack.pack_gates[str(l)].weight.detach().clone(), pack.pack_gates[str(l)].bias.detach().clone())
        for l in (1, 3)
    }
    assert any(torch.count_nonzero(w) > 0 for w, _ in trained_gates.values())
    assert any(not torch.allclose(b, torch.tensor([2.0])) for _, b in trained_gates.values())

    # 3. Persistence across save() + mount_pack()
    coder.reset_memory()
    with torch.no_grad():
        trained_logits = coder.trunk(toks).detach().clone()
    coder.unmount_all(save=True)
    reloaded = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
    for l in (1, 3):
        w_exp, b_exp = trained_gates[l]
        assert torch.equal(reloaded.pack_gates[str(l)].weight, w_exp)
        assert torch.equal(reloaded.pack_gates[str(l)].bias, b_exp)
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), trained_logits, atol=1e-6)
    coder.unmount_all(save=False)

    # 4. Legacy routers.pt without pack_gates / pack_gate_adam loads cleanly with default init
    r_path = p_dir / "routers.pt"
    rec = torch.load(r_path, map_location="cpu", weights_only=True)
    rec.pop("pack_gates", None)
    rec.pop("pack_gate_adam", None)
    torch.save(rec, r_path)

    legacy_pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
    for l in (1, 3):
        g_mod = legacy_pack.pack_gates[str(l)]
        assert torch.count_nonzero(g_mod.weight) == 0
        assert torch.allclose(g_mod.bias, torch.tensor([2.0]))
    with torch.no_grad():
        out_legacy = coder.trunk(toks)
    assert torch.isfinite(out_legacy).all()


def test_cross_window_episode_step_trains_householder_s_tile(tmp_path: Path) -> None:
    torch.manual_seed(53)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    coder = UpcycledTiledCoder(trunk)
    p_dir = tmp_path / "pack_episode"
    init_upcycle_pack(
        p_dir, "pack_episode", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=2, top_k=2, mem_rank=16,
    )
    pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)

    # Two cross-window episodes sharing the exact same chunk2 query prefix [1..6] but
    # requiring different target tokens (40,41 vs 50,51) that depend solely on chunk1.
    c1_a = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    c2_a = torch.tensor([[1, 2, 3, 4, 5, 6, 40, 41]])
    c1_b = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27]])
    c2_b = torch.tensor([[1, 2, 3, 4, 5, 6, 50, 51]])

    # 1. Warm up 1 episode step so Day-0 zero-init w_mo becomes non-zero, then verify
    #    live cross-window autograd produces non-zero gradients on w_mk, w_mv, w_mq, w_mo.
    m0 = coder.train_episode_step(c1_a, c2_a, lr=1e-2)
    assert m0["updated_tiles"] > 0

    coder.reset_memory()
    coder.trunk(input_ids=c1_a)
    logits2 = coder.trunk(input_ids=c2_a)
    loss2 = nn.functional.cross_entropy(logits2[:, :-1].reshape(-1, logits2.size(-1)), c2_a[:, 1:].reshape(-1))
    tiles = list(pack.cache.tiles.values())
    mem_params = {
        name: [getattr(t, name).weight for t in tiles]
        for name in ("w_mk", "w_mv", "w_mq", "w_mo")
    }
    flat_params = [p for plist in mem_params.values() for p in plist]
    grads = torch.autograd.grad(loss2, flat_params, allow_unused=True)
    idx = 0
    for name, plist in mem_params.items():
        g_slice = grads[idx : idx + len(plist)]
        idx += len(plist)
        assert any(g is not None and float(g.norm().item()) > 0.0 for g in g_slice), f"Expected non-zero grad for {name}"
    coder.reset_memory()

    # 2. Train alternating episodes via train_episode_step and confirm chunk2 loss drops
    def _eval_pair(warm: bool) -> float:
        total = 0.0
        with torch.no_grad():
            for c1, c2 in ((c1_a, c2_a), (c1_b, c2_b)):
                coder.reset_memory()
                if warm:
                    coder.trunk(input_ids=c1)
                lg = coder.trunk(input_ids=c2)
                total += float(nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), c2[:, 1:].reshape(-1)))
        coder.reset_memory()
        return total / 2.0

    initial_warm_loss = _eval_pair(warm=True)
    for _ in range(25):
        coder.train_episode_step(c1_a, c2_a, lr=1e-2)
        coder.train_episode_step(c1_b, c2_b, lr=1e-2)

    final_warm_loss = _eval_pair(warm=True)
    final_cold_loss = _eval_pair(warm=False)
    assert final_warm_loss < initial_warm_loss
    assert final_warm_loss < final_cold_loss

    # 3. Verify train_step(..., reset_mem=False) retains detached S across calls while reset_mem=True clears it
    coder.reset_memory()
    coder.train_step(c1_a, lr=1e-3, reset_mem=False)
    assert any(t.S is not None and not t.S.requires_grad and float(t.S.norm().item()) > 0.0 for t in pack.cache.tiles.values())
    coder.train_step(c2_a, lr=1e-3, reset_mem=True)
    assert all(t.S is None or float(t.S.norm().item()) == 0.0 for t in pack.cache.tiles.values())


def test_product_key_router_upcycle_train_spawn_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(67)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    base_logits = trunk(toks).detach().clone()

    coder = UpcycledTiledCoder(trunk)
    p_dir = tmp_path / "pack_pk"
    init_upcycle_pack(
        p_dir, "pack_pk", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=4, top_k=2, use_product_key=True,
    )
    pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
    assert pack.cfg.use_product_key is True
    for l in (1, 3):
        r = pack.routers[str(l)]
        assert isinstance(r, ProductKeyTileRouter)
        assert r.side == 2 and r.n_tiles == 4

    # 1. Day-0 bit-exact identity with use_product_key=True
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)

    # 2. train_step updates ProductKeyTileRouter parameters cleanly
    pk_before = {
        l: [p.detach().clone() for p in pack.routers[str(l)].router_params()]
        for l in (1, 3)
    }
    loss_0 = coder.train_step(toks, lr=5e-3)["loss"]
    for _ in range(4):
        m = coder.train_step(toks, lr=5e-3)
    assert m["loss"] < loss_0 and m["updated_tiles"] > 0
    for l in (1, 3):
        r = pack.routers[str(l)]
        assert any(not torch.equal(p.detach(), b) for p, b in zip(r.router_params(), pk_before[l]))

    # 3. spawn_tiles() expands tiles_per_layer across a side boundary (4 -> 6, side 2 -> 3)
    #    preserving existing k1, k2 rows bit-for-bit
    old_k = {l: (pack.routers[str(l)].k1.detach().clone(), pack.routers[str(l)].k2.detach().clone()) for l in (1, 3)}
    assert pack.spawn_tiles(extra_per_layer=2, jitter=1e-3, seed=13) == 6
    assert pack.cfg.tiles_per_layer == 6
    for l in (1, 3):
        r = pack.routers[str(l)]
        assert isinstance(r, ProductKeyTileRouter)
        assert r.side == 3 and r.n_tiles == 6
        assert r.k1.shape == (3, r.pk_dim) and r.k2.shape == (3, r.pk_dim)
        assert torch.equal(r.k1.detach()[:2], old_k[l][0])
        assert torch.equal(r.k2.detach()[:2], old_k[l][1])

    # Continue training on expanded ProductKeyTileRouter without errors
    m_after = coder.train_step(toks, lr=5e-3)
    assert m_after["updated_tiles"] > 0

    # 4. save() + mount_pack() reloads cleanly with exact logits
    coder.reset_memory()
    with torch.no_grad():
        trained_logits = coder.trunk(toks).detach().clone()
    coder.unmount_all(save=True)
    reloaded = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
    assert reloaded.cfg.use_product_key is True and reloaded.cfg.tiles_per_layer == 6
    for l in (1, 3):
        r = reloaded.routers[str(l)]
        assert isinstance(r, ProductKeyTileRouter) and r.side == 3 and r.n_tiles == 6
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), trained_logits, atol=1e-6)


def test_quantized_slab_shrinks_disk_footprint_and_reloads(tmp_path: Path) -> None:
    torch.manual_seed(73)
    trunk = _TinyTrunk(vocab=64, d=64, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))

    p_fp32 = tmp_path / "pack_fp32"
    p_q8 = tmp_path / "pack_q8"
    init_upcycle_pack(
        p_fp32, "pack_fp32", "tiny", d_model=64, d_ff=256,
        hook_layers=(1, 3), tiles_per_layer=4, top_k=2, mem_rank=16, quantize_slab=False,
    )
    init_upcycle_pack(
        p_q8, "pack_q8", "tiny", d_model=64, d_ff=256,
        hook_layers=(1, 3), tiles_per_layer=4, top_k=2, mem_rank=16, quantize_slab=True,
    )

    # Train FP32 pack and save to tiles.slab
    torch.manual_seed(101)
    coder_fp32 = UpcycledTiledCoder(trunk)
    coder_fp32.mount_pack(p_fp32, resident_tiles=4, l2_tiles=8)
    for _ in range(4):
        coder_fp32.train_step(toks, lr=5e-3)
    coder_fp32.unmount_all(save=True)

    # Train identical INT8-slab pack, capture pre-save logits, and save to tiles.slab
    torch.manual_seed(101)
    coder_q8 = UpcycledTiledCoder(trunk)
    coder_q8.mount_pack(p_q8, resident_tiles=4, l2_tiles=8)
    for _ in range(4):
        coder_q8.train_step(toks, lr=5e-3)
    coder_q8.reset_memory()
    with torch.no_grad():
        pre_save_logits = coder_q8.trunk(toks).detach().clone()
    coder_q8.unmount_all(save=True)

    fp32_bytes = (p_fp32 / "tiles.slab").stat().st_size
    q8_bytes = (p_q8 / "tiles.slab").stat().st_size
    # Trained tiles store weights + INT8 Adam (2 B/param), so 4B->1B weights yields ~1.85-2.0x total slab reduction
    assert q8_bytes > 0 and fp32_bytes >= 1.8 * q8_bytes, (
        f"Expected quantized slab to be >= 1.8x smaller (fp32={fp32_bytes}, q8={q8_bytes})"
    )

    # Reload quantized pack and verify finite, closely matching logits + clean train_step
    reloaded = coder_q8.mount_pack(p_q8, resident_tiles=4, l2_tiles=8)
    assert reloaded.cfg.quantize_slab is True
    with torch.no_grad():
        reloaded_logits = coder_q8.trunk(toks)
    assert torch.isfinite(reloaded_logits).all()
    assert torch.allclose(reloaded_logits, pre_save_logits, atol=5e-2, rtol=5e-2)

    m = coder_q8.train_step(toks, lr=5e-3)
    assert m["updated_tiles"] > 0 and torch.isfinite(torch.tensor(m["loss"]))


def test_run_continual_train_episodic_mode(tmp_path: Path) -> None:
    torch.manual_seed(89)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    coder = UpcycledTiledCoder(trunk)
    p_dir = tmp_path / "pack_episodic_cli"
    init_upcycle_pack(
        p_dir, "pack_episodic_cli", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=2, top_k=2, mem_rank=16,
    )
    pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)

    # Snapshot initial Householder memory weights across all tiles before episodic training
    before = {
        (l, k, name): getattr(pack.cache.get(pack.tile_id(l, k)), name).weight.detach().clone()
        for l in (1, 3) for k in range(2) for name in ("w_mk", "w_mv", "w_mq", "w_mo")
    }
    corpus = torch.randint(0, 64, (1, 96))
    summary = run_continual_train(coder, corpus, steps=4, seq_len=16, lr=5e-3, seed=7, episodic=True)

    assert summary["steps"] == 4
    assert summary["skipped_steps"] == 0
    assert summary["tiles_per_layer"] == [2]
    assert torch.isfinite(torch.tensor(summary["initial_loss"]))
    assert torch.isfinite(torch.tensor(summary["final_loss"]))

    # Verify w_mk, w_mv, w_mq, w_mo were all updated by episodic cross-window BPTT
    for name in ("w_mk", "w_mv", "w_mq", "w_mo"):
        assert any(
            not torch.equal(getattr(pack.cache.get(pack.tile_id(l, k)), name).weight.detach(), before[(l, k, name)])
            for l in (1, 3) for k in range(2)
        ), f"Expected {name} to be updated during episodic continual training"


def test_all_hook_layers_receive_updates_under_small_resident_cache_and_aux_free_balance(tmp_path: Path) -> None:
    torch.manual_seed(97)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))
    coder = UpcycledTiledCoder(trunk)
    p_dir = tmp_path / "pack_pin_balance"
    init_upcycle_pack(
        p_dir, "pack_pin_balance", "tiny", d_model=32, d_ff=64,
        hook_layers=(0, 1, 2, 3), tiles_per_layer=4, top_k=2,
    )
    pack = coder.mount_pack(p_dir, resident_tiles=3, l2_tiles=8)

    m = coder.train_step(toks, lr=5e-3)
    assert m["updated_tiles"] >= 8
    # 1. Strict post-step resident bound
    assert len(pack.cache.tiles) <= 3
    assert pack.cache.pin_active is False

    # Snapshot updated router_bias before saving
    saved_bias = {str(l): pack.router_bias[str(l)].detach().clone() for l in (0, 1, 2, 3)}
    assert any(torch.count_nonzero(b) > 0 for b in saved_bias.values())

    pack.save()
    idx_data = json.loads((p_dir / "tiles.idx.json").read_text(encoding="utf-8"))
    saved_tids = {int(k) for k in idx_data}

    # 2. Every single hooked layer (0, 1, 2, 3) has updated tiles saved in tiles.idx.json with non-zero w_down norm
    coder.unmount_all(save=False)
    reloaded = coder.mount_pack(p_dir, resident_tiles=3, l2_tiles=8)
    for l in (0, 1, 2, 3):
        layer_tids = [reloaded.tile_id(l, k) for k in range(4) if reloaded.tile_id(l, k) in saved_tids]
        assert len(layer_tids) > 0, f"Expected saved tiles in tiles.idx.json for hook layer {l}"
        assert any(
            float(reloaded.cache.get(tid).w_down.weight.norm().item()) > 0.0 for tid in layer_tids
        ), f"Expected non-zero w_down norm for hook layer {l}"

    # 3. router_bias persists cleanly across save() + mount_pack()
    for l in (0, 1, 2, 3):
        assert torch.equal(reloaded.router_bias[str(l)], saved_bias[str(l)])


def test_quantize_frozen_trunk_trains_and_generates(tmp_path: Path) -> None:
    torch.manual_seed(109)
    trunk = _TinyTrunk(vocab=64, d=32, n_layers=4)
    q_trunk = quantize_frozen_trunk(trunk)
    toks = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        base_logits = q_trunk(toks).detach().clone()
    assert torch.isfinite(base_logits).all()

    coder = UpcycledTiledCoder(q_trunk)
    p_dir = tmp_path / "pack_qtrunk"
    init_upcycle_pack(
        p_dir, "pack_qtrunk", "tiny", d_model=32, d_ff=64,
        hook_layers=(1, 3), tiles_per_layer=4, top_k=2,
    )
    pack = coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
    assert len(pack.qv_adapters) == 4  # 2 layers x (q, v)

    # 1. Day-0 bit-exact identity on dynamically quantized trunk
    with torch.no_grad():
        assert torch.allclose(coder.trunk(toks), base_logits, atol=1e-6)

    # 2. Continual train_step flows non-zero gradients into specialist pack & drops loss
    loss_0 = coder.train_step(toks, lr=5e-3)["loss"]
    for _ in range(5):
        m = coder.train_step(toks, lr=5e-3)
    assert m["updated_tiles"] > 0 and m["loss"] < loss_0
    assert any(float(t.w_down.weight.norm().item()) > 0.0 for t in pack.cache.tiles.values())
    assert any(float(qv.b.weight.norm().item()) > 0.0 for qv in pack.qv_adapters.values())

    # 3. Forward/generation produces finite logits distinct from Day-0 base
    coder.reset_memory()
    with torch.no_grad():
        out_logits = coder.trunk(toks)
    assert torch.isfinite(out_logits).all()
    assert not torch.allclose(out_logits, base_logits, atol=1e-4)


def test_int4_slab_shrinks_disk_below_int8_and_reloads(tmp_path: Path) -> None:
    torch.manual_seed(113)
    trunk = _TinyTrunk(vocab=64, d=64, n_layers=4)
    toks = torch.randint(0, 64, (2, 16))

    p_fp32 = tmp_path / "pack_fp32"
    p_q8 = tmp_path / "pack_q8"
    p_q4 = tmp_path / "pack_q4"
    for p_dir, name, bits in ((p_fp32, "pack_fp32", 0), (p_q8, "pack_q8", 8), (p_q4, "pack_q4", 4)):
        init_upcycle_pack(
            p_dir, name, "tiny", d_model=64, d_ff=512,
            hook_layers=(1, 3), tiles_per_layer=4, top_k=2, mem_rank=16, slab_bits=bits,
        )
        torch.manual_seed(131)
        coder = UpcycledTiledCoder(trunk)
        coder.mount_pack(p_dir, resident_tiles=4, l2_tiles=8)
        for _ in range(4):
            coder.train_step(toks, lr=5e-3)
        coder.unmount_all(save=True)

    fp32_bytes = (p_fp32 / "tiles.slab").stat().st_size
    q8_bytes = (p_q8 / "tiles.slab").stat().st_size
    q4_bytes = (p_q4 / "tiles.slab").stat().st_size
    assert q4_bytes > 0 and q4_bytes < q8_bytes, (
        f"Expected INT4 slab < INT8 slab (fp32={fp32_bytes}, q8={q8_bytes}, q4={q4_bytes})"
    )
    assert fp32_bytes >= 2.2 * q4_bytes, (
        f"Expected INT4 slab >= 2.2x smaller than FP32 (fp32={fp32_bytes}, q4={q4_bytes})"
    )

    coder_q4 = UpcycledTiledCoder(trunk)
    reloaded = coder_q4.mount_pack(p_q4, resident_tiles=4, l2_tiles=8)
    assert reloaded.cfg.slab_bits == 4
    with torch.no_grad():
        reloaded_logits = coder_q4.trunk(toks)
    assert torch.isfinite(reloaded_logits).all()

    m = coder_q4.train_step(toks, lr=5e-3)
    assert m["updated_tiles"] > 0 and torch.isfinite(torch.tensor(m["loss"]))
