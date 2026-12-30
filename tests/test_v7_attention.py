"""Flow tests for Arm V7-A (cross-head output projection + QK-RMSNorm) and Arm V7-B (RoPE + Hybrid RoPE-NoPE)."""
from __future__ import annotations

from pathlib import Path
import shutil

import torch

from honey_world.tiles import grow, step as S
from honey_world.tiles.model import Tile, TilesConfig, _apply_rope, batch_grid
from honey_world.tiles.pager import tile_parameters
from honey_world.tiles.train import parameters


def test_legacy_backward_compat(tmp_path: Path) -> None:
    """Default TilesConfig keeps tile.o=None, 7 tile parameters, and bit-exact equivalence with pos_mode=''."""
    cfg_legacy = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, alibi=True)
    cfg_explicit = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, alibi=False, pos_mode="alibi")
    t1 = Tile(cfg_legacy, seed=42, tile_index=0)
    t2 = Tile(cfg_explicit, seed=42, tile_index=0)
    assert t1.o is None and t2.o is None
    assert len(tile_parameters(t1)) == 7
    assert parameters(cfg_legacy) == parameters(cfg_explicit)

    torch.manual_seed(0)
    x = torch.randn(16, 32)
    ctx = torch.randn(16, 32)
    seq, pos = batch_grid(torch.zeros(2, 8, dtype=torch.long))
    out1 = t1(x, ctx, seq, pos, seq, width=8)
    out2 = t2(x, ctx, seq, pos, seq, width=8)
    assert torch.equal(out1, out2)

    cfg_none_legacy = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, alibi=False)
    cfg_none_explicit = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, alibi=True, pos_mode="none")
    t3 = Tile(cfg_none_legacy, seed=42, tile_index=0)
    t4 = Tile(cfg_none_explicit, seed=42, tile_index=0)
    assert torch.equal(t3(x, ctx, seq, pos, seq, width=8), t4(x, ctx, seq, pos, seq, width=8))


def test_v7a_out_proj_qk_norm_train_persist_resume_and_grow(tmp_path: Path) -> None:
    """attn_out_proj=True + qk_norm=True trains, updates o.weight, persists with packed_slab+quantized_adam, resumes, and splits."""
    base_cfg = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, waves=2, pre_norm=True)
    cfg = TilesConfig(
        d_model=32, n_tiles=4, visits=2, ffn_mult=2, n_heads=4, waves=2, pre_norm=True,
        attn_out_proj=True, qk_norm=True, pos_mode="hybrid_rope_nope",
    )
    assert parameters(cfg) == parameters(base_cfg) + cfg.n_tiles * (cfg.d_model * cfg.d_model)

    pages = tmp_path / "pages"
    model = S.build(cfg, pages, capacity=2, seed=7, packed_slab=True, quantized_adam=True)
    o_before = {k: model.cache.get(k).o.weight.detach().clone() for k in range(cfg.n_tiles)}
    assert all(len(tile_parameters(model.cache.get(k))) == 8 for k in range(cfg.n_tiles))

    torch.manual_seed(11)
    batch1 = torch.randint(0, cfg.vocab_size, (2, 16))
    batch2 = torch.randint(0, cfg.vocab_size, (2, 16))
    m1 = model.step(batch1)
    assert m1["loss"] > 0.0
    changed_o = [k for k in range(cfg.n_tiles) if not torch.equal(o_before[k], model.cache.get(k).o.weight)]
    assert len(changed_o) > 0, "Expected at least one visited tile to update o.weight"
    for k in changed_o:
        model.cache.get(k)
        assert "o" in model.cache.adam[k], f"Expected Adam state for 'o' on tile {k}"

    # Persist with packed_slab=True and quantized_adam=True, then reload from an isolated copy and verify exact logits + resume step
    model.save(pages)
    pages_copy = tmp_path / "pages_copy"
    shutil.copytree(pages, pages_copy)
    reloaded = S.load(pages_copy, capacity=2, packed_slab=True)
    reloaded.quantized_adam = True
    assert reloaded.cfg.attn_out_proj is True
    assert reloaded.cfg.qk_norm is True
    assert reloaded.cfg.pos_mode == "hybrid_rope_nope"
    assert torch.allclose(S.predict(model, batch2), S.predict(reloaded, batch2), atol=1e-6)

    # Exact resume equivalence for the next step
    model.step(batch2)
    reloaded.step(batch2)
    assert torch.allclose(S.predict(model, batch1), S.predict(reloaded, batch1), atol=1e-5)

    # Neurogenesis split_checkpoint preserves o.weight and adam schema
    grown_pages = tmp_path / "grown"
    reloaded.save(pages)
    new_cfg = grow.split_checkpoint(pages, grown_pages, factor=2, jitter=1e-4, seed=3)
    assert new_cfg.n_tiles == cfg.n_tiles * 2
    assert new_cfg.attn_out_proj is True
    assert new_cfg.qk_norm is True
    assert new_cfg.pos_mode == "hybrid_rope_nope"

    grown_model = S.load(grown_pages, capacity=4, packed_slab=True)
    for k in range(new_cfg.n_tiles):
        t = grown_model.cache.get(k)
        assert t.o is not None
        assert "o" in grown_model.cache.adam[k]["names"]
    m_grown = grown_model.step(batch1)
    assert m_grown["loss"] > 0.0


def test_v7b_hybrid_rope_nope_shift_invariance() -> None:
    """hybrid_rope_nope rotates first nh//2 heads and leaves remaining nh//2 heads strictly shift/distance-invariant."""
    nh, L, dh = 4, 10, 8
    torch.manual_seed(123)
    q = torch.randn(nh, L, dh)
    k = torch.randn(nh, L, dh)
    pos_a = torch.arange(L)
    pos_b = torch.arange(L) + 17  # shifted positions

    q_a = _apply_rope(q, pos_a, n_rope_heads=nh // 2)
    k_a = _apply_rope(k, pos_a, n_rope_heads=nh // 2)
    q_b = _apply_rope(q, pos_b, n_rope_heads=nh // 2)
    k_b = _apply_rope(k, pos_b, n_rope_heads=nh // 2)

    # First nh // 2 heads ARE rotated (values change with absolute position, but relative dot products are preserved)
    assert not torch.allclose(q_a[: nh // 2], q[: nh // 2])
    assert torch.allclose(
        torch.bmm(q_a[: nh // 2], k_a[: nh // 2].transpose(1, 2)),
        torch.bmm(q_b[: nh // 2], k_b[: nh // 2].transpose(1, 2)),
        atol=1e-5,
    )

    # Remaining nh // 2 heads are strictly unrotated (NoPE): identical to raw q/k regardless of position or distance
    assert torch.equal(q_a[nh // 2 :], q[nh // 2 :])
    assert torch.equal(k_a[nh // 2 :], k[nh // 2 :])
    assert torch.equal(q_b[nh // 2 :], q[nh // 2 :])
    assert torch.equal(k_b[nh // 2 :], k[nh // 2 :])

    # End-to-end Tile check: identical key-value content at distance 1 vs distance 6 gives identical NoPE head scores
    cfg = TilesConfig(d_model=32, n_tiles=2, visits=1, ffn_mult=2, n_heads=4, pos_mode="hybrid_rope_nope", qk_norm=True)
    tile = Tile(cfg, seed=5, tile_index=0)
    with torch.no_grad():
        # Zero out RoPE heads' V projections so only NoPE heads contribute to attended output
        tile.v.weight[:16].zero_()
        ctx_near = torch.zeros(1, 8, 32)
        ctx_far = torch.zeros(1, 8, 32)
        key_tok = torch.randn(32)
        query_tok = torch.randn(32)
        # Put identical key_tok at pos 6 (distance 1) vs pos 1 (distance 6), query at pos 7
        ctx_near[0, 6] = key_tok
        ctx_near[0, 7] = query_tok
        ctx_far[0, 1] = key_tok
        ctx_far[0, 7] = query_tok
        seq = torch.tensor([0])
        pos = torch.tensor([7])
        ctx_seq = torch.zeros(8, dtype=torch.long)
        out_near = tile(query_tok.unsqueeze(0), ctx_near.view(8, 32), seq, pos, ctx_seq, width=8)
        out_far = tile(query_tok.unsqueeze(0), ctx_far.view(8, 32), seq, pos, ctx_seq, width=8)
        assert torch.allclose(out_near, out_far, atol=1e-6)
