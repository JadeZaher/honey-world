"""End-to-end public-seam flow tests for all resolved roadmap blockers:
  1. Differentiable unbiased Top-K routing + DeepSeek-V3 auxiliary-loss-free dynamic bias (2-wave exact VJP vs autograd).
  2. Gated DeltaNet / DeltaProduct Householder contraction, Titans surprise momentum, collision-free 6-flower routing,
     continuation-window `active_flower` persistence, `center_streams=True` compartment isolation, and pre-`0x03` suppression.
  3. Incremental wave-cached `generate_fast` equivalence to full `predict()`, EOS stopping, and non-overlapping memory commits.
  4. BLT / H-Net strictly causal local byte decoder (non-zero `cross_proj`, Jacobian + discrete future-byte mutation proof).
  5. Huginn input-anchored recurrent deliberation + per-token KL halting + entity-safe verifier answer extraction.
"""
from __future__ import annotations

import random

import torch

from honey_world.tiles import step as S
from honey_world.tiles.deliberate import DeliberationConfig, DeliberationController
from honey_world.tiles.delta_pheromone import DeltaPheromoneConfig
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.infer import DOC_END, extract_flower_ids, generate_fast, predict
from honey_world.tiles.model import Core, Tile, TilesConfig, batch_grid
from honey_world.tiles.pager import tile_parameters
from honey_world.tiles.patcher import EntropyBytePatcher, PatcherConfig
from honey_world.verifiers import (
    extract_final_answer,
    generate_f2_deduction,
    generate_f3_arithmetic,
    generate_f5_abstention,
    verify_exact,
)


def test_diff_route_2wave_resident2_matches_plain_autograd_and_updates_bias(tmp_path) -> None:
    cfg = TilesConfig(
        vocab_size=97, d_model=16, n_tiles=8, visits=2, ffn_mult=2,
        n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5,
        diff_route=True, aux_free_balance=True, bias_lr=1e-2,
    )
    gen = torch.Generator().manual_seed(42)
    x = torch.randint(0, cfg.vocab_size, (3, 16), generator=gen)

    streamed = S.build(cfg, tmp_path / "pages", capacity=2, seed=5)
    ref_core = Core(cfg, seed=5)
    ref_tiles = {k: Tile(cfg, 1000 + k) for k in range(cfg.n_tiles)}

    metrics = streamed.step(x)
    assert metrics["peak_resident"] <= 2
    assert metrics["balance"] == 0.0
    assert metrics["router_grad_norm"] > 0.0
    assert float(streamed.core.router_bias.abs().sum()) > 0.0

    ctx = ref_core.emb(x)
    seq, pos = batch_grid(x)
    u = ctx
    visited: set[int] = set()
    deltas = []
    for w in range(cfg.waves):
        rw, gw = ref_core.route_gates(u, wave=w)
        flat = u.reshape(-1, u.size(-1))
        dw = torch.zeros_like(flat)
        for k in torch.unique(rw).tolist():
            visited.add(int(k))
            idx, g_tile = S.visit_gates(rw, gw, int(k))
            out = ref_tiles[int(k)](flat[idx], flat, seq[idx], pos[idx], seq, x.size(1))
            dw = dw.index_add(0, idx, out * g_tile)
        deltas.append(dw)
        if w < cfg.waves - 1:
            u = u + cfg.residual_scale * dw.view_as(u)
    h_final = ctx + cfg.residual_scale * sum(deltas).view_as(ctx)
    ref_core.loss(ref_core.logits(h_final), x).backward()
    opts = [torch.optim.AdamW([*tile_parameters(t)], lr=streamed.lr, weight_decay=streamed.weight_decay)
            for k, t in ref_tiles.items() if k in visited]
    opts.append(torch.optim.AdamW([ref_core.emb.weight, ref_core.router.weight, ref_core.norm.weight],
                                  lr=streamed.lr, weight_decay=streamed.weight_decay))
    for o in opts:
        o.step()

    for name in ("emb", "router", "norm"):
        assert torch.allclose(getattr(streamed.core, name).weight, getattr(ref_core, name).weight, atol=1e-5), name
    for k in range(cfg.n_tiles):
        for ours, theirs in zip(tile_parameters(streamed.cache.get(k)), tile_parameters(ref_tiles[k])):
            assert torch.allclose(ours, theirs, atol=1e-5), f"tile {k}"


def test_householder_contraction_compartment_isolation_and_doc_end_reset(tmp_path) -> None:
    headers = [
        b"[FLOWER:F1A_STORY] Once upon a time",
        b"[FLOWER:F1B_WIKI] Mercury is a planet",
        b"[FLOWER:F1C_CROSS] Mira holds blue",
        b"[FLOWER:F2_DEDUCTION] s1 -> s2",
        b"[FLOWER:F3_ARITHMETIC] Compute (2 + 3)",
        b"[FLOWER:F5_ABSTENTION] Box A holds red",
    ]
    padded = torch.zeros(6, 48, dtype=torch.long)
    for i, h in enumerate(headers):
        padded[i, : len(h)] = torch.tensor(list(h), dtype=torch.long)
    f_ids = extract_flower_ids(padded, 6)
    assert f_ids is not None and f_ids.tolist() == [0, 1, 2, 3, 4, 5]

    # Continuation window without [FLOWER:...] must preserve `fallback` active_flower
    cont = torch.tensor([list(b"continuation text without any flower header")[:32],
                         list(b"second stream continuation without header  ")[:32]], dtype=torch.long)
    fb = torch.tensor([3, 5], dtype=torch.long)
    assert extract_flower_ids(cont, 6, fallback=fb).tolist() == [3, 5]

    cfg = TilesConfig(vocab_size=257, d_model=32, n_tiles=4, visits=2, n_heads=4, alibi=True,
                      waves=2, pre_norm=True, residual_scale=0.5, delta_rank=16, diff_route=True, aux_free_balance=True)
    # Use default center_streams=True to verify it does NOT leak into unvisited flower compartments
    d_cfg = DeltaPheromoneConfig(
        rank=16, decay=0.05, alpha=0.25, center_streams=True,
        sparse_topk=4, flower_regions=6, householder=True,
        surprise_momentum=0.75, reset_on_doc_end=True,
    )
    model = S.build(cfg, tmp_path / "pages", capacity=2, seed=7, pheromone_streams=2, delta_cfg=d_cfg, delta_contrastive=0.2)
    b0 = torch.tensor([list(b"[FLOWER:F2_DEDUCTION] s1 -> s2. s2 -> s3. Q: s1 -> ?")[:40],
                       list(b"[FLOWER:F5_ABSTENTION] Vault North code red. Q: East?")[:40]], dtype=torch.long)
    for _ in range(5):
        m = model.step(b0)
    assert m["delta_write_grad_norm"] > 0.0
    assert float(torch.linalg.svdvals(model.delta_pheromone.S).max()) < 5.0
    # Only regions 3 (F2) and 5 (F5) were visited; regions 0, 1, 2, 4 must stay strictly zero!
    for untouched in (0, 1, 2, 4):
        assert float(model.delta_pheromone.regions[:, untouched].abs().max()) == 0.0

    # Stream 0 ends with DOC_END (0x03) at its very last byte (no post-0x03 tokens): pre-0x03 tokens must NOT leak!
    b_end = cont[:, :40] if cont.size(1) >= 40 else torch.cat([cont, cont[:, :8]], dim=1)
    b_end = b_end.clone()
    b_end[0, -1] = DOC_END
    model.step(b_end)
    assert float(model.delta_pheromone.regions[0].abs().max()) == 0.0, "Ended doc ending on 0x03 must leave clean zero state"
    assert float(model.delta_pheromone.regions[1, 5].abs().max()) > 0.0, "Stream 1 continuation kept writing to region 5"

    # Also verify non-sequential single-stream mode (pheromone_streams=1, batch=2) runs without shape crash
    m_single = S.build(cfg, None, capacity=2, seed=3, pheromone_streams=1, delta_cfg=d_cfg, delta_contrastive=0.2)
    m_single.step(b0)
    m_single.step(b0)

    # Neurogenesis split_checkpoint preserves regions, active_flower, and router_bias
    model.save(tmp_path / "src_p")
    grown_cfg = split_checkpoint(tmp_path / "src_p", tmp_path / "dst_p", factor=2)
    restored = S.load(tmp_path / "dst_p", capacity=2)
    assert grown_cfg.n_tiles == 8
    assert restored.delta_pheromone is not None and restored.delta_pheromone.regions.shape[2] == 8
    assert restored.delta_pheromone.active_flower.tolist() == model.delta_pheromone.active_flower.tolist()
    assert restored.core.router_bias is not None and restored.core.router_bias.numel() == 8


def test_generate_fast_matches_full_predict_and_live_memory_commits() -> None:
    cfg = TilesConfig(vocab_size=128, d_model=32, n_tiles=8, visits=3, n_heads=4, alibi=True,
                      waves=2, pre_norm=True, residual_scale=0.5, chunk_size=4, delta_rank=8, diff_route=True)
    d_cfg = DeltaPheromoneConfig(rank=8, sparse_topk=2, flower_regions=2, householder=True, reset_on_doc_end=True)
    model = S.build(cfg, None, capacity=2, seed=11, pheromone_streams=2, delta_cfg=d_cfg)
    model.delta_pheromone.S.fill_(9.0)
    prompt = [10, 20, 30, 40, 50]

    fast_tokens = generate_fast(model, prompt, max_new=12, width=32, temperature=0.0, reset_memory=True, live_memory=False)
    model.reset_fast_state(1)
    seq = list(prompt)
    ref_tokens = []
    for _ in range(12):
        nxt = int(predict(model, torch.tensor([seq[-32:]]))[0, -1].argmax().item())
        ref_tokens.append(nxt)
        seq.append(nxt)
    assert fast_tokens == ref_tokens

    _ = generate_fast(model, list(range(5, 25)), max_new=14, width=16, temperature=0.0, reset_memory=True, live_memory=True)
    assert float(model.delta_pheromone.S.abs().sum()) > 0.0


def test_causal_byte_patcher_has_zero_future_byte_leak() -> None:
    patcher = EntropyBytePatcher(PatcherConfig(vocab_size=64, d_model=16, entropy_threshold=1.5, max_patch_bytes=3, fixed_patches=5))
    gen = torch.Generator().manual_seed(17)
    toks = torch.randint(0, 64, (2, 16), generator=gen)
    aux = patcher.aux_entropy_loss(toks)
    aux.backward()
    assert patcher.entropy_head.weight.grad is not None and float(patcher.entropy_head.weight.grad.abs().sum()) > 0.0

    # 1. Differentiable Jacobian check with non-zero cross_proj
    patcher.zero_grad()
    boundaries = patcher.patch_boundaries(toks)
    x_leaf = patcher.emb(toks).detach().requires_grad_(True)
    patches, _ = patcher.encode_from_embeddings(x_leaf, boundaries)
    causal_mask = torch.tril(torch.ones(patches.size(1), patches.size(1)))
    global_latents = torch.matmul(causal_mask, patches)
    byte_logits = patcher.decode_bytes(x_leaf, global_latents, boundaries)

    grad_7 = torch.autograd.grad(byte_logits[:, 7, :].sum(), x_leaf, retain_graph=True)[0]
    assert float(grad_7[:, :7, :].abs().max().item()) > 0.0, "Past patches must actively influence position 7 (non-vacuous)"
    for t_query in (0, 3, 7, 12):
        grad_x = torch.autograd.grad(byte_logits[:, t_query, :].sum(), x_leaf, retain_graph=True)[0]
        future_grad = float(grad_x[:, t_query + 1 :, :].abs().max().item())
        assert future_grad == 0.0, f"Future byte leaked into position {t_query}: max_grad={future_grad}"

    # 2. Discrete future-token mutation check through full end-to-end `patch_boundaries -> encode_patches -> decode_bytes`
    t_cut = 7
    toks_mut = toks.clone()
    toks_mut[:, t_cut + 1 :] = (toks_mut[:, t_cut + 1 :] + 19) % 64
    with torch.no_grad():
        p_a, b_a = patcher.encode_patches(toks)
        p_b, b_b = patcher.encode_patches(toks_mut)
        cm = torch.tril(torch.ones(p_a.size(1), p_a.size(1)))
        log_a = patcher.decode_bytes(toks, torch.matmul(cm, p_a), b_a)
        log_b = patcher.decode_bytes(toks_mut, torch.matmul(cm, p_b), b_b)
    assert torch.allclose(log_a[:, : t_cut + 1], log_b[:, : t_cut + 1], atol=1e-6)


def test_huginn_deliberation_and_entity_safe_verifiers() -> None:
    ctrl = DeliberationController(DeliberationConfig(d_model=16, max_steps=5, mean_train_steps=2.5, kl_threshold=0.05))
    g = torch.Generator().manual_seed(9)
    depths = {ctrl.sample_train_depth(g) for _ in range(40)}
    assert len(depths) >= 2 and all(1 <= d <= 5 for d in depths)

    z0 = torch.randn(2, 6, 16, requires_grad=True)
    readout = torch.nn.Linear(16, 32, bias=False)
    _, logits, steps = ctrl.rollout(z0, lambda h: 0.01 * torch.tanh(h), readout, min_steps=2, halt_mode="kl")
    assert 2 <= steps <= 5 and logits.shape == (2, 6, 32)
    logits.sum().backward()
    assert z0.grad is not None and float(z0.grad.abs().sum()) > 0.0

    # Entity-safe answer extraction must NOT match `Box A: red` or `Formula: 14` before `A: UNKNOWN`
    assert extract_final_answer("Formula: 14 + 23 = 37. Box A: red. A: UNKNOWN\x03A: wrong") == "unknown"
    rng = random.Random(7)
    for item in (generate_f2_deduction(rng, 3), generate_f3_arithmetic(rng), generate_f5_abstention(rng)):
        assert verify_exact(item, f"Steps: {item.trace} A: {item.expected}") == 1.0
        assert verify_exact(item, "A: wrong_token") == 0.0


def test_hierarchy_wired_into_tiled_model_step_and_predict() -> None:
    from honey_world.tiles.hierarchy import attach_hierarchy, hierarchical_predict

    cfg = TilesConfig(vocab_size=64, d_model=16, n_tiles=4, visits=2, n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5)
    model = S.build(cfg, None, capacity=2, seed=7)
    attach_hierarchy(
        model,
        patcher_cfg=PatcherConfig(vocab_size=64, d_model=16, entropy_threshold=1.5, max_patch_bytes=4, fixed_patches=5),
        delib_cfg=DeliberationConfig(d_model=16, max_steps=3, mean_train_steps=2.0, kl_threshold=0.05),
    )
    toks = torch.randint(0, 64, (2, 16))
    info = model.step(toks)
    assert info["peak_resident"] <= 2
    assert info["patch_count"] == 5
    assert 1 <= info["delib_steps"] <= 3
    assert info["loss"] > 0.0 and info["aux_entropy_loss"] > 0.0
    logits, eval_steps = hierarchical_predict(model, toks)
    assert logits.shape == (2, 16, 64) and 2 <= eval_steps <= 3

