"""One exact training step with a bounded resident set: stream tiles for the forward pass, then update each visited tile."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Core, TilesConfig, batch_grid
from .pager import PageStore, ResidentCache, adam_step, fresh_state, tile_parameters
from .pheromone import PheromoneConfig, PheromoneField


def visit_positions(routes: torch.Tensor, tile: int) -> torch.Tensor:
    """Flattened indices of the positions that visit `tile`."""
    return (routes == tile).any(dim=-1).reshape(-1).nonzero(as_tuple=True)[0]


class TiledModel:
    """A core plus tiles held by a resident cache; `step` never holds more than the cache's capacity of tiles."""

    def __init__(self, cfg: TilesConfig, core: Core, cache: ResidentCache, lr: float = 1e-3, weight_decay: float = 0.01,
                 router_balance: float = 0.02, pheromone: PheromoneField | None = None, jepa_weight: float = 0.0) -> None:
        self.cfg, self.core, self.cache = cfg, core, cache
        self.lr, self.weight_decay, self.router_balance = lr, weight_decay, router_balance
        self.pheromone = pheromone
        self.jepa_weight = jepa_weight
        self.core_adam = fresh_state()
        self.core_adam["names"] = ["emb", "router", "norm"]

    def _tile_inputs(self, ctx: torch.Tensor, index: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor) -> tuple:
        flat = ctx.reshape(-1, ctx.size(-1))
        return flat[index], flat, seq[index], pos[index], seq, ctx.size(1)

    def step(self, tokens: torch.Tensor) -> dict:
        """One next-byte step on a [B, T] batch; tiles are visited one at a time, so only the cache is resident."""
        ctx = self.core.emb(tokens)
        bias = self.pheromone.route_affinity(ctx.detach()) if self.pheromone is not None else None
        routes = self.core.routes(ctx.detach(), route_bias=bias)
        seq, pos = batch_grid(tokens)
        tiles = torch.unique(routes).tolist()
        tile_sum = sum_tiles(self, ctx, tokens, routes=routes)
        tile_sum = tile_sum.detach().requires_grad_(True)
        logits = self.core.logits((ctx.reshape(-1, ctx.size(-1)) + tile_sum).reshape(*tokens.shape, -1))
        loss = self.core.loss(logits, tokens)
        with torch.no_grad():
            tok_ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1), reduction="none")
            surprisal = torch.zeros(tokens.size(0), tokens.size(1), device=tokens.device)
            surprisal[:, :-1] = tok_ce.view(tokens.size(0), tokens.size(1) - 1)
            # Multi-layer signals, z-scored per sequence so no single scale dominates softmax
            def _z(t: torch.Tensor) -> torch.Tensor:
                return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
            emb_dist = (ctx.detach() - ctx.detach().mean(dim=1, keepdim=True)).norm(dim=-1)
            r_logits = self.core.router(ctx.detach())
            top2 = r_logits.topk(min(2, self.cfg.n_tiles), dim=-1).values
            route_margin = top2[..., 0] - top2[..., -1]
            pos_salience_flat = (_z(surprisal) + _z(emb_dist) + _z(route_margin)).reshape(-1)
            neg_salience_flat = (-pos_salience_flat)
        probs = F.softmax(self.core.router(ctx).reshape(-1, self.cfg.n_tiles), dim=-1).mean(dim=0)
        share = torch.tensor([visit_positions(routes, k).numel() for k in range(self.cfg.n_tiles)], device=tokens.device, dtype=torch.float32) / routes[..., 0].numel()
        total = loss + self.router_balance * self.cfg.n_tiles * (probs * share).sum()
        jepa_val = 0.0
        if self.jepa_weight > 0.0 and self.pheromone is not None and float(self.pheromone.field.abs().sum()) > 0.0:
            seq_probs = F.softmax(self.core.router(ctx), dim=-1).mean(dim=1)  # [B, n_tiles]
            p_field = self.pheromone._ensure_batch(tokens.size(0), ctx.device).detach()  # [B, n_tiles, D]
            pred_lat = torch.bmm(seq_probs.unsqueeze(1), p_field).squeeze(1)  # [B, D]
            target_lat = (ctx + tile_sum.view_as(ctx)).mean(dim=1).detach()   # [B, D]
            jepa_mse = F.mse_loss(F.normalize(pred_lat, dim=-1), F.normalize(target_lat, dim=-1))
            var_floor = F.relu(0.1 - pred_lat.std(dim=0, unbiased=False)).mean() if tokens.size(0) > 1 else torch.zeros((), device=ctx.device)
            jepa_loss = jepa_mse + var_floor
            total = total + self.jepa_weight * jepa_loss
            jepa_val = float(jepa_loss.detach())
        core_params = [self.core.emb.weight, self.core.router.weight, self.core.norm.weight]
        g_tile, *core_grads = torch.autograd.grad(total, (tile_sum, *core_params))
        emb_grad = torch.zeros_like(g_tile)  # what the tiles read of the embedding, gathered tile by tile
        for tile in tiles:  # phase B: exact gradient and one Adam step for each visited tile, one tile at a time
            index = visit_positions(routes, tile)
            x, flat, s, p, all_seq, width = self._tile_inputs(ctx, index, seq, pos)
            resident = self.cache.get(tile)
            x = x.detach().requires_grad_()  # a separate leaf: the context gradient must not include the input's own path
            p_vec = self.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if self.pheromone is not None else None
            out = resident(x, flat, s, p, all_seq, width, pheromone=p_vec, act_pheromone=p_vec)
            *gradients, g_x, g_ctx = torch.autograd.grad(out, (*tile_parameters(resident), x, flat), grad_outputs=g_tile[index])
            adam_step(tile_parameters(resident), gradients, self.cache.adam[tile], self.lr, self.weight_decay)
            if self.pheromone is not None:
                self.pheromone.deposit(tile, out, seq=s, salience=pos_salience_flat[index], neg_salience=neg_salience_flat[index])
            emb_grad.index_add_(0, index, g_x)
            emb_grad += g_ctx
            self.cache.mark_dirty(tile)
        if self.pheromone is not None:
            self.pheromone.evaporate()
        emb_total = core_grads[0] + torch.zeros_like(self.core.emb.weight).index_add(0, tokens.reshape(-1), emb_grad)
        adam_step(core_params, [emb_total, *core_grads[1:]], self.core_adam, self.lr, self.weight_decay)
        return {"loss": float(loss.detach()), "jepa_loss": jepa_val, "tiles": len(tiles)}

    def save(self, root: Path) -> None:
        """Writes every resident tile back and the core; nothing stays only in memory."""
        for index in list(self.cache.tiles):
            self.cache.evict(index)
        root.mkdir(parents=True, exist_ok=True)
        payload = {"core": self.core.state_dict(), "adam": self.core_adam, "cfg": vars(self.cfg)}
        if self.pheromone is not None:
            payload["pheromone"] = {
                "cfg": vars(self.pheromone.cfg),
                "field": self.pheromone.field.detach().cpu(),
                "neg_field": self.pheromone.neg_field.detach().cpu(),
            }
        torch.save(payload, root / "core.pt")

    def close(self) -> None:
        """Writes changed tiles back and releases every resident tile."""
        for index in list(self.cache.tiles):
            self.cache.evict(index)


def build(cfg: TilesConfig, root: Path | None, capacity: int, seed: int = 0,
          pheromone_cfg: PheromoneConfig | None = None, jepa_weight: float = 0.0,
          pheromone_streams: int = 1) -> TiledModel:
    """A model over a page store (or in memory only when `root` is None) keeping `capacity` tiles resident."""
    store = PageStore(root) if root else None
    field = PheromoneField(cfg.n_tiles, cfg.d_model, pheromone_cfg, batch_size=pheromone_streams) if pheromone_cfg is not None else None
    return TiledModel(cfg, Core(cfg, seed), ResidentCache(cfg, store, capacity), pheromone=field, jepa_weight=jepa_weight)


def load(root: Path, capacity: int = 1 << 30) -> TiledModel:
    """Rebuilds a saved model; tiles come back from the store page by page."""
    record = torch.load(root / "core.pt", weights_only=True)
    config = TilesConfig(**{k: record["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in record["cfg"]})
    core = Core(config)
    core.load_state_dict(record["core"])
    cache = ResidentCache(config, PageStore(root), capacity)
    p_field = None
    if "pheromone" in record:
        pr = record["pheromone"]
        pcfg = PheromoneConfig(**{k: pr["cfg"][k] for k in PheromoneConfig.__dataclass_fields__ if k in pr["cfg"]})
        p_field = PheromoneField(config.n_tiles, config.d_model, pcfg, batch_size=pr["field"].size(0))
        p_field.field.copy_(pr["field"])
        p_field.neg_field.copy_(pr["neg_field"])
    model = TiledModel(config, core, cache, pheromone=p_field)
    model.core_adam = record["adam"]
    return model




def sum_tiles(model: TiledModel, ctx: torch.Tensor, tokens: torch.Tensor, routes: torch.Tensor | None = None) -> torch.Tensor:
    """Sum of visited tile outputs per position [B*T, D], one tile resident at a time and without gradients."""
    if routes is None:
        bias = model.pheromone.route_affinity(ctx.detach()) if model.pheromone is not None else None
        routes = model.core.routes(ctx.detach(), route_bias=bias)
    seq, pos = batch_grid(tokens)
    tile_sum = torch.zeros_like(ctx).reshape(-1, ctx.size(-1))
    with torch.no_grad():
        for tile in torch.unique(routes).tolist():
            index = visit_positions(routes, tile)
            x, flat, s, p, all_seq, width = model._tile_inputs(ctx, index, seq, pos)
            p_vec = model.pheromone.tile_context(tile, x.device, batch_size=tokens.size(0)) if model.pheromone is not None else None
            tile_sum[index] += model.cache.get(tile)(x.detach(), flat.detach(), s, p, all_seq, width, pheromone=p_vec, act_pheromone=p_vec)
    return tile_sum


@torch.no_grad()
def predict(model: TiledModel, tokens: torch.Tensor) -> torch.Tensor:
    """Next-byte logits [B, T, vocab] with no update; used for held-out loss and greedy text."""
    ctx = model.core.emb(tokens)
    return model.core.logits((ctx.reshape(-1, ctx.size(-1)) + sum_tiles(model, ctx, tokens)).reshape(*tokens.shape, -1))


@torch.no_grad()
def greedy(model: TiledModel, prompt: list[int], max_new: int, width: int = 256) -> list[int]:
    """Greedy continuation of a byte prompt; the window is cropped to the last `width` bytes."""
    seq = list(prompt)
    for _ in range(max_new):
        x = torch.tensor([seq[-width:]], device=model.core.emb.weight.device)
        seq.append(int(predict(model, x)[0, -1].argmax()))
    return seq[len(prompt):]
