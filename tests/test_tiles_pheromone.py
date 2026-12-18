"""Flow tests for O(n*T) per-sequence tile attention and ant-colony pheromone stigmergy."""
from __future__ import annotations

import torch

from honey_world.tiles.model import Core, Tile, TilesConfig, batch_grid
from honey_world.tiles.pager import ResidentCache
from honey_world.tiles.pheromone import PheromoneBank, PheromoneConfig, PheromoneField
from honey_world.tiles.step import TiledModel, predict


def test_per_sequence_attention_matches_flattened_reference():
    """O(n*T) per-sequence attention must match the original [n, B*T] masked attention."""
    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=4, visits=2, ffn_mult=2)
    tile = Tile(cfg, seed=7)
    torch.manual_seed(11)
    b, t = 4, 12
    tokens = torch.randint(0, cfg.vocab_size, (b, t))
    core = Core(cfg, seed=7)
    ctx = core.emb(tokens).reshape(-1, cfg.d_model)
    seq, pos = batch_grid(tokens)
    index = torch.tensor([0, 3, 12, 15, 29, 47])
    out = tile(ctx[index], ctx, seq[index], pos[index], seq, t)

    # Reference [n, B*T] attention
    ctx_pos = torch.arange(t).repeat(b)
    allowed = (seq[index].unsqueeze(1) == seq.unsqueeze(0)) & (ctx_pos.unsqueeze(0) <= pos[index].unsqueeze(1))
    scores = (tile.q(ctx[index]) @ tile.k(ctx).T) * (cfg.d_model ** -0.5)
    attended = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ tile.v(ctx)
    h = tile.norm(ctx[index] + attended)
    ref = attended + tile.w_down(torch.nn.functional.silu(tile.w_gate(h)) * tile.w_up(h))

    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_pheromone_field_deposit_evaporation_and_step_flow():
    """PheromoneField deposits on visited tiles, evaporates across steps, and changes downstream logits."""
    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2)
    core = Core(cfg, seed=3)
    cache = ResidentCache(cfg, store=None, capacity=2)
    field = PheromoneField(cfg.n_tiles, cfg.d_model, PheromoneConfig(decay=0.2, deposit_rate=0.5, route_bias=0.5))
    model = TiledModel(cfg, core, cache, lr=1e-3, pheromone=field)

    torch.manual_seed(5)
    batch = torch.randint(0, cfg.vocab_size, (2, 16))
    assert float(field.field.abs().sum()) == 0.0
    logits_before = predict(model, batch)

    info = model.step(batch)
    assert info["loss"] > 0.0
    norm_after_step = float(field.field.norm())
    assert norm_after_step > 0.0

    # Evaporation alone strictly shrinks the field
    field.evaporate()
    assert float(field.field.norm()) < norm_after_step

    # Non-zero pheromone field influences subsequent predictions
    logits_after = predict(model, batch)
    assert not torch.allclose(logits_before, logits_after)


def test_surprisal_weighted_deposit_prioritizes_salient_tokens():
    """High-salience (high-surprisal) tokens must dominate the deposited pheromone over frequent low-salience tokens."""
    field = PheromoneField(n_tiles=2, d_model=8, cfg=PheromoneConfig(decay=0.0, deposit_rate=1.0))
    common = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rare = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    outputs = torch.stack([common, common, common, common, rare])
    salience = torch.tensor([0.1, 0.1, 0.1, 0.1, 8.0])  # rare token has high surprisal
    field.deposit(0, outputs, salience=salience)
    vec = field.field[0, 0]
    assert float(vec[1]) > float(vec[0]) * 5.0


def test_dual_channel_positive_and_negative_pheromones_repel_common_attract_rare():
    """Positive trail attracts and negative (no-entry) trail repels in route_affinity."""
    field = PheromoneField(n_tiles=2, d_model=8, cfg=PheromoneConfig(decay=0.0, deposit_rate=1.0, route_bias=1.0, neg_weight=1.0))
    common = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rare = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    outputs = torch.stack([common, common, rare])
    field.deposit(0, outputs, salience=torch.tensor([0.1, 0.1, 8.0]), neg_salience=torch.tensor([8.0, 8.0, 0.1]))
    ctx = torch.stack([common, rare]).unsqueeze(0)  # [1, 2, 8]
    aff = field.route_affinity(ctx)[0, :, 0]        # affinity to tile 0 for [common, rare]
    assert float(aff[1]) > 0.0  # rare token attracted
    assert float(aff[0]) < 0.0  # common/repetitive token repelled


def test_pheromone_bank_multi_timescale_and_activation_modulation():
    """Fast/slow pheromone channels evaporate at distinct rates, flower channels allocate cleanly,
    and act_pheromone modulates Tile.forward's gated FFN output."""
    bank = PheromoneBank(n_tiles=4, d_model=16, batch_size=2)
    vec = torch.ones(2, 16)
    bank.channels["alarm"].deposit(0, vec)
    bank.channels["pred"].deposit(0, vec)
    fl = bank.flower_channel("animal")
    fl.deposit(0, vec)
    bank.evaporate_all()
    # Fast alarm decays more than slow pred, which decays more than very-slow flower channel
    assert float(bank.channels["alarm"].field.norm()) < float(bank.channels["pred"].field.norm()) < float(fl.field.norm())

    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=4, visits=2, ffn_mult=2)
    tile = Tile(cfg, seed=7)
    core = Core(cfg, seed=7)
    tokens = torch.randint(0, 32, (2, 8))
    ctx = core.emb(tokens).reshape(-1, 16)
    seq, pos = batch_grid(tokens)
    idx = torch.tensor([0, 3, 9, 14])
    out_plain = tile(ctx[idx], ctx, seq[idx], pos[idx], seq, 8)
    out_mod = tile(ctx[idx], ctx, seq[idx], pos[idx], seq, 8, act_pheromone=torch.ones(2, 16))
    assert not torch.allclose(out_plain, out_mod)


def test_alibi_multihead_breaks_prefix_permutation_blindness():
    """Depth-1 Tile without ALiBi is permutation-invariant over prefixes ('cat ' == 'act ' at ' ');
    4-head ALiBi breaks permutation symmetry with zero extra parameters."""
    tokens = torch.tensor([[99, 97, 116, 32], [97, 99, 116, 32]])  # "cat " vs "act "
    seq, pos = batch_grid(tokens)
    space_idx = torch.tensor([3, 7])

    cfg_nope = TilesConfig(vocab_size=128, d_model=16, n_tiles=2, visits=1, ffn_mult=2, n_heads=1, alibi=False)
    core = Core(cfg_nope, seed=7)
    ctx = core.emb(tokens).reshape(-1, 16)
    tile_nope = Tile(cfg_nope, seed=11)
    out_nope = tile_nope(ctx[space_idx], ctx, seq[space_idx], pos[space_idx], seq, 4)
    assert torch.allclose(out_nope[0], out_nope[1], atol=1e-6)

    cfg_alibi = TilesConfig(vocab_size=128, d_model=16, n_tiles=2, visits=1, ffn_mult=2, n_heads=4, alibi=True)
    tile_alibi = Tile(cfg_alibi, seed=11)
    out_alibi = tile_alibi(ctx[space_idx], ctx, seq[space_idx], pos[space_idx], seq, 4)
    assert not torch.allclose(out_alibi[0], out_alibi[1], atol=1e-4)


def test_disjoint_two_wave_step_matches_monolithic_autograd(tmp_path):
    """Arm P1 Rev 2: 2-wave disjoint-bank streaming step at resident=2 must match monolithic full-graph
    autograd + AdamW updates across Core and every visited Wave-1 / Wave-2 tile."""
    import torch.nn.functional as F
    from honey_world.tiles.pager import PageStore, adam_step, fresh_state, tile_parameters
    from honey_world.tiles.step import build, visit_positions

    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5)
    paged = build(cfg, tmp_path / "paged", capacity=2, seed=5)
    paged.router_balance = 0.02

    # Build identical monolithic reference
    ref_core = Core(cfg, seed=5)
    ref_tiles = [Tile(cfg, seed=1000 + i) for i in range(cfg.n_tiles)]
    ref_core_adam = fresh_state()
    ref_core_adam["names"] = ["emb", "router", "norm"]
    ref_tile_adams = [fresh_state() for _ in range(cfg.n_tiles)]

    torch.manual_seed(19)
    tokens = torch.randint(0, cfg.vocab_size, (2, 10))

    # Monolithic reference forward + backward
    ctx = ref_core.emb(tokens)
    seq, pos = batch_grid(tokens)
    u = ctx
    bank = cfg.n_tiles // cfg.waves
    bal = torch.zeros(())
    routes_ref = []
    for w in range(cfg.waves):
        rw = ref_core.routes(u.detach(), wave=w)
        routes_ref.append(rw)
        start, end = w * bank, (w + 1) * bank
        r_in = F.rms_norm(u.detach(), (cfg.d_model,))
        probs_w = F.softmax(ref_core.router(r_in)[..., start:end].reshape(-1, bank), dim=-1).mean(dim=0)
        counts = torch.bincount((rw - start).reshape(-1), minlength=bank).float() / rw[..., 0].numel()
        bal = bal + paged.router_balance * bank * (probs_w * counts).sum()
        flat = u.reshape(-1, cfg.d_model)
        dw = torch.zeros_like(flat)
        for k in torch.unique(rw).tolist():
            idx = visit_positions(rw, k)
            dw = dw.index_add(0, idx, ref_tiles[k](flat[idx], flat, seq[idx], pos[idx], seq, tokens.size(1)))
        u = u + cfg.residual_scale * dw.view_as(u)
    loss_ref = ref_core.loss(ref_core.logits(u), tokens)
    total_ref = loss_ref + bal
    total_ref.backward()

    for k in range(cfg.n_tiles):
        if any(p.grad is not None for p in tile_parameters(ref_tiles[k])):
            grads = [p.grad for p in tile_parameters(ref_tiles[k])]
            adam_step(tile_parameters(ref_tiles[k]), grads, ref_tile_adams[k], paged.lr, paged.weight_decay)
    core_ps = [ref_core.emb.weight, ref_core.router.weight, ref_core.norm.weight]
    adam_step(core_ps, [p.grad for p in core_ps], ref_core_adam, paged.lr, paged.weight_decay)

    # Paged resident=2 step
    info = paged.step(tokens)
    assert paged.cache.peak_resident <= 2
    assert abs(info["loss"] - float(loss_ref.detach())) < 1e-5
    assert torch.allclose(paged.core.emb.weight, ref_core.emb.weight, atol=1e-5, rtol=1e-5)
    assert torch.allclose(paged.core.router.weight, ref_core.router.weight, atol=1e-5, rtol=1e-5)
    assert torch.allclose(paged.core.norm.weight, ref_core.norm.weight, atol=1e-5, rtol=1e-5)
    for k in set(torch.unique(routes_ref[0]).tolist() + torch.unique(routes_ref[1]).tolist()):
        pt = paged.cache.get(k)
        for p_got, p_ref in zip(tile_parameters(pt), tile_parameters(ref_tiles[k])):
            assert torch.allclose(p_got, p_ref, atol=1e-5, rtol=1e-5)


def test_p3_one_step_differentiable_write_gate_gets_cross_window_gradient():
    """Arm P3 Rev 2: 1-step cross-window write credit produces non-zero write_grad_norm on step 2,
    while Control C3 (detach_write=True) keeps write_grad_norm == 0."""
    from honey_world.tiles.step import build

    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5, diff_write=True)
    p_cfg = PheromoneConfig(decay=0.10, deposit_rate=0.25, route_bias=0.50)
    torch.manual_seed(23)
    w1 = torch.randint(0, 32, (2, 10))
    w2 = torch.randint(0, 32, (2, 10))

    m_p3 = build(cfg, None, capacity=2, seed=7, pheromone_cfg=p_cfg, pheromone_streams=2, detach_write=False)
    m_p3.step(w1)
    info_p3 = m_p3.step(w2)
    assert info_p3["write_grad_norm"] > 0.0
    assert float(m_p3.core.write_proj.weight.abs().sum()) > 0.0

    m_c3 = build(cfg, None, capacity=2, seed=7, pheromone_cfg=p_cfg, pheromone_streams=2, detach_write=True)
    m_c3.step(w1)
    info_c3 = m_c3.step(w2)
    assert info_c3["write_grad_norm"] == 0.0


def test_p4_causal_chunk_routing_has_no_future_leak_and_l2_absorbs_writes(tmp_path):
    """Arm P4 Rev 2: chunk c routes strictly from chunk c-1 (zero future leakage), max_active_tiles bounds
    unique tiles per step, and L2PageStore absorbs evictions in RAM with 0 disk writes until flush()."""
    from honey_world.tiles.step import build

    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=16, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, chunk_size=4, max_active_tiles=4)
    core = Core(cfg, seed=7)
    torch.manual_seed(3)
    t1 = torch.randint(0, 32, (2, 12))
    t2 = t1.clone()
    t2[:, 8:] = (t2[:, 8:] + 1) % 32  # mutate chunk 2 only
    r1 = core.routes(core.emb(t1))
    r2 = core.routes(core.emb(t2))
    # Chunk 0, chunk 1, AND chunk 2's routes (which depend only on chunks <2) must be bit-identical
    assert torch.equal(r1, r2)
    assert torch.unique(r1).numel() <= 4

    model = build(cfg, tmp_path / "l2", capacity=2, seed=7, l2_tiles=8)
    model.step(t1)
    assert model.cache.store.writes == 0  # absorbed in L2 RAM
    model.save(tmp_path / "l2")
    assert model.cache.store.writes > 0   # flushed to disk on save()


def test_progressive_tile_split_preserves_function_and_doubles_capacity(tmp_path):
    """Progressive tile growth (neurogenesis): splitting a trained 2-wave checkpoint by 2x
    doubles n_tiles per wave bank while keeping step-0 loss close to the parent."""
    from honey_world.tiles.grow import split_checkpoint
    from honey_world.tiles.step import build, load

    cfg = TilesConfig(vocab_size=32, d_model=16, n_tiles=6, visits=2, ffn_mult=2,
                      n_heads=4, alibi=True, waves=2, pre_norm=True, residual_scale=0.5)
    src = tmp_path / "parent"
    dst = tmp_path / "child"
    m = build(cfg, src, capacity=2, seed=7)
    torch.manual_seed(9)
    tokens = torch.randint(0, 32, (2, 10))
    m.step(tokens)
    m.save(src)
    parent_loss = float(m.core.loss(predict(m, tokens), tokens))

    new_cfg = split_checkpoint(src, dst, factor=2, jitter=1e-4, seed=7)
    assert new_cfg.n_tiles == 12
    child = load(dst, capacity=2)
    child_loss = float(child.core.loss(predict(child, tokens), tokens))
    assert abs(child_loss - parent_loss) < 0.05
