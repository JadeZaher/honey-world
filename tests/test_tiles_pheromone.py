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
