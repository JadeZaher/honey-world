"""Tiled core gates from docs/TILED-CORE-SPEC.md: residency bound, all-resident equivalence, credit isolation, restore, cleanup."""
import os

import torch

from honey_world.tiles import step as S
from honey_world.tiles.model import Core, Tile, TilesConfig, batch_grid
from honey_world.tiles.pager import tile_parameters

CFG = TilesConfig(vocab_size=97, d_model=16, n_tiles=8, visits=2, ffn_mult=4)


def tokens(batch: int = 2, width: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG.vocab_size, (batch, width), generator=generator)


def reference_step(core: Core, tiles: dict, x: torch.Tensor, lr: float, weight_decay: float, balance: float) -> None:
    """The same model written plainly: one graph over all tiles, backprop, and torch.optim.AdamW on every parameter."""
    ctx = core.emb(x)
    routes = core.routes(ctx.detach())
    seq, pos = batch_grid(x)
    flat = ctx.reshape(-1, ctx.size(-1))
    total = torch.zeros_like(flat)
    for k, tile in tiles.items():
        index = S.visit_positions(routes, k)
        total = total.index_add(0, index, tile(flat[index], flat, seq[index], pos[index], seq, x.size(1)))
    logits = core.logits((flat + total).reshape(*x.shape, -1))
    probs = torch.softmax(core.router(ctx).reshape(-1, core.cfg.n_tiles), -1).mean(0)
    share = torch.tensor([S.visit_positions(routes, k).numel() for k in range(core.cfg.n_tiles)], dtype=torch.float32) / routes[..., 0].numel()
    (core.loss(logits, x) + balance * core.cfg.n_tiles * (probs * share).sum()).backward()
    visited = set(torch.unique(routes).tolist())  # only visited tiles take a step, as in the tiled core
    optimizers = [torch.optim.AdamW([*tile_parameters(t)], lr=lr, weight_decay=weight_decay) for k, t in tiles.items() if k in visited]
    optimizers.append(torch.optim.AdamW([core.emb.weight, core.router.weight, core.norm.weight], lr=lr, weight_decay=weight_decay))
    [o.step() for o in optimizers]


def snapshot(model: S.TiledModel) -> list[torch.Tensor]:
    return [p.detach().clone() for p in (model.core.emb.weight, model.core.router.weight, model.core.norm.weight)] + [
        p.detach().clone() for k in range(model.cfg.n_tiles) for p in tile_parameters(model.cache.get(k))]


def test_all_resident_step_equals_a_plain_reference_step() -> None:
    x = tokens()
    model = S.build(CFG, None, capacity=CFG.n_tiles)  # every tile resident: the plain computation, streamed
    reference_core, reference_tiles = Core(CFG, 0), {k: Tile(CFG, 1000 + k) for k in range(CFG.n_tiles)}
    model.step(x)
    reference_step(reference_core, reference_tiles, x, model.lr, model.weight_decay, model.router_balance)
    for name in ("emb", "router", "norm"):
        assert torch.allclose(getattr(model.core, name).weight, getattr(reference_core, name).weight, atol=1e-6), name
    for k in range(CFG.n_tiles):
        for ours, theirs in zip(tile_parameters(model.cache.get(k)), tile_parameters(reference_tiles[k])):
            assert torch.allclose(ours, theirs, atol=1e-6)


def test_resident_memory_does_not_grow_with_the_number_of_tiles() -> None:
    resident = {}
    for n_tiles in (8, 32):
        cfg = TilesConfig(**{**vars(CFG), "n_tiles": n_tiles})
        model = S.build(cfg, None, capacity=2)  # two tiles resident, whatever the model size
        model.step(tokens())
        per_tile = sum(p.numel() * p.element_size() for p in tile_parameters(next(iter(model.cache.tiles.values()))))
        assert model.cache.peak_resident <= 2 and model.cache.resident_bytes() <= 2 * 3 * per_tile  # weights plus two Adam moments
        resident[n_tiles] = model.cache.resident_bytes()
    assert resident[32] <= 2 * 3 * per_tile and resident[8] <= 2 * 3 * per_tile  # one ceiling at both sizes


def test_only_visited_tiles_change() -> None:
    cfg = TilesConfig(**{**vars(CFG), "visits": 1})
    x = tokens(batch=1, width=4)
    model = S.build(cfg, None, capacity=cfg.n_tiles)
    visited = {int(k) for k in torch.unique(model.core.routes(model.core.emb(x))).tolist()}
    assert len(visited) < cfg.n_tiles, "this batch must leave some tiles unvisited for the test to mean anything"
    before = {k: [p.clone() for p in tile_parameters(model.cache.get(k))] for k in range(cfg.n_tiles)}
    model.step(x)
    for k in range(cfg.n_tiles):
        changed = any(not torch.equal(b, a) for b, a in zip(before[k], tile_parameters(model.cache.get(k))))
        assert changed == (k in visited), k
        if k not in visited:
            assert model.cache.adam[k]["step"] == 0


def test_save_and_reload_reproduces_the_next_step(tmp_path) -> None:
    x1, x2 = tokens(), tokens(seed=1)
    straight = S.build(CFG, None, capacity=CFG.n_tiles)
    straight.step(x1)
    paged = S.build(CFG, tmp_path, capacity=2)
    paged.step(x1)
    paged.save(tmp_path)
    restored = S.load(tmp_path, capacity=2)
    restored.step(x2)
    straight.step(x2)
    for ours, theirs in zip(snapshot(straight), snapshot(restored)):
        assert torch.allclose(ours, theirs, atol=1e-6)


def test_close_leaves_no_resident_tile_and_pages_can_be_removed(tmp_path) -> None:
    model = S.build(CFG, tmp_path / "pages", capacity=2)
    model.step(tokens())
    model.close()
    assert model.cache.tiles == {} and model.cache.resident_bytes() == 0
    files = sorted((tmp_path / "pages").glob("tile-*.pt"))
    assert files, "visited tiles were written back"
    for path in files:  # on Windows this fails while any handle is open
        os.remove(path)
    assert not list((tmp_path / "pages").glob("tile-*.pt"))
