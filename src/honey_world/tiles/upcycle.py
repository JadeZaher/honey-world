"""Tiled-MoE Upcycling: mount pure-FFN paged Honey-World Specialist Tile Packs onto a frozen pretrained code trunk.

Preserves Day-1 coding quality (zero-initialized `w_down` -> bit-exact trunk identity at step 0),
reuses Honey-World's `PackedSlabStore` + `L2PageStore` + per-row INT8 `sqrt(v)` paged Adam (`pager.py`),
and supports multi-pack co-mounting with zero base-model catastrophic forgetting.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hardware import detect_hardware
from .pager import L2PageStore, PackedSlabStore, adam_step, cpu_adam, cpu_state, fresh_state


@dataclass(frozen=True)
class UpcyclePackConfig:
    name: str
    base_model: str
    d_model: int
    d_ff: int
    hook_layers: tuple[int, ...]
    tiles_per_layer: int = 4
    top_k: int = 2
    mem_rank: int = 32
    attn_lora_rank: int = 16
    layer_stride: int = 10000
    use_product_key: bool = False
    quantize_slab: bool = False
    slab_bits: int = 0
    created_at: str = ""


def _grow_router_moment(entry: torch.Tensor | tuple, extra_rows: int) -> torch.Tensor | tuple:
    """Append `extra_rows` zero rows along dim 0 of an FP32 or per-row INT8 quantized Adam moment."""
    if isinstance(entry, tuple) and len(entry) == 2:
        q, sc = entry
        q_pad = torch.zeros((extra_rows, *q.shape[1:]), dtype=q.dtype, device=q.device)
        q_new = torch.cat([q, q_pad], dim=0)
        if isinstance(sc, torch.Tensor):
            sc_pad = torch.zeros((extra_rows, *sc.shape[1:]), dtype=sc.dtype, device=sc.device)
            return (q_new, torch.cat([sc, sc_pad], dim=0))
        return (q_new, sc)
    pad = torch.zeros((extra_rows, *entry.shape[1:]), dtype=entry.dtype, device=entry.device)
    return torch.cat([entry, pad], dim=0)


class FFNTile(nn.Module):
    """Hybrid Specialist Tile: SwiGLU FFN + O(1) contractive Householder fast-weight memory `S` (r x r)."""

    def __init__(self, d_model: int, d_ff: int, seed: int = 0, mem_rank: int = 32) -> None:
        super().__init__()
        self.seed = seed
        self.mem_rank = mem_rank
        self.norm = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        torch.manual_seed(seed)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.zeros_(self.w_down.weight)  # Day-0 exact identity with frozen pretrained trunk
        if mem_rank > 0:
            self.w_mq = nn.Linear(d_model, mem_rank, bias=False)
            self.w_mk = nn.Linear(d_model, mem_rank, bias=False)
            self.w_mv = nn.Linear(d_model, mem_rank, bias=False)
            self.w_mo = nn.Linear(mem_rank, d_model, bias=False)
            self.w_mbeta = nn.Linear(d_model, 1, bias=True)
            for layer in (self.w_mq, self.w_mk, self.w_mv):
                nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(self.w_mo.weight)  # Day-0 exact identity
            nn.init.zeros_(self.w_mbeta.weight)
            nn.init.zeros_(self.w_mbeta.bias)
            self.register_buffer("S", torch.zeros(mem_rank, mem_rank), persistent=False)
        else:
            self.w_mq = self.w_mk = self.w_mv = self.w_mo = self.w_mbeta = None
            self.S = None

    def reset_memory(self) -> None:
        if self.S is not None:
            self.S = torch.zeros_like(self.S.detach())

    def detach_memory(self) -> None:
        if self.S is not None:
            self.S = self.S.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        out = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        if self.mem_rank > 0 and self.w_mq is not None and self.S is not None:
            q = F.normalize(self.w_mq(h), dim=-1)
            mem_read = self.w_mo(q @ self.S.T)
            out = out + mem_read
            # Gated token-level batched delta-rule write (out-of-place for autograd safety;
            # stays differentiable during training so episodic BPTT flows across chunks through `self.S`).
            k = F.normalize(self.w_mk(h), dim=-1)  # [N, r]
            v = self.w_mv(h)  # [N, r]
            beta = 0.25 * torch.sigmoid(self.w_mbeta(h))  # [N, 1]
            err = v - (k @ self.S.T)  # [N, r]
            delta_s = ((beta * err).T @ k) / max(1, h.size(0))  # [r, r]
            self.S = 0.95 * self.S + delta_s
        return out


def ffn_tile_params(tile: FFNTile) -> list[torch.Tensor]:
    ps = [tile.w_gate.weight, tile.w_up.weight, tile.w_down.weight, tile.norm.weight]
    if tile.mem_rank > 0 and tile.w_mq is not None:
        ps += [tile.w_mq.weight, tile.w_mk.weight, tile.w_mv.weight, tile.w_mo.weight, tile.w_mbeta.weight, tile.w_mbeta.bias]
    return ps


def fresh_ffn_adam(mem_rank: int = 32) -> dict:
    names = ["w_gate", "w_up", "w_down", "norm"]
    if mem_rank > 0:
        names += ["w_mq", "w_mk", "w_mv", "w_mo", "w_mbeta_w", "w_mbeta_b"]
    return {"step": 0, "names": names}


class ProductKeyTileRouter(nn.Module):
    """O(sqrt(N)) Product-Key router for scaling a single specialist pack to 1,000 -> 1,000,000+ tiles."""

    def __init__(self, d_model: int, n_tiles: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_tiles = n_tiles
        self.side = max(1, math.ceil(math.sqrt(n_tiles)))
        self.pk_dim = max(16, min(64, d_model // 8))
        self.q1 = nn.Linear(d_model, self.pk_dim, bias=False)
        self.q2 = nn.Linear(d_model, self.pk_dim, bias=False)
        self.k1 = nn.Parameter(torch.empty(self.side, self.pk_dim))
        self.k2 = nn.Parameter(torch.empty(self.side, self.pk_dim))
        nn.init.normal_(self.q1.weight, std=0.02)
        nn.init.normal_(self.q2.weight, std=0.02)
        nn.init.normal_(self.k1, std=0.02)
        nn.init.normal_(self.k2, std=0.02)

    def router_params(self) -> list[torch.Tensor]:
        return [self.q1.weight, self.q2.weight, self.k1, self.k2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.q1(x) @ self.k1.T  # [..., side]
        s2 = self.q2(x) @ self.k2.T  # [..., side]
        scores = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).reshape(*x.shape[:-1], self.side * self.side)
        return scores[..., : self.n_tiles]

    @torch.no_grad()
    def expand(self, new_n_tiles: int, jitter: float = 1e-3, seed: int = 7) -> int:
        """Grow `n_tiles` (and `side` if needed) while preserving existing `k1, k2` rows bit-for-bit."""
        new_side = max(1, math.ceil(math.sqrt(new_n_tiles)))
        extra_side = new_side - self.side
        if extra_side > 0:
            old_side = self.side
            g = torch.Generator(device="cpu").manual_seed(seed)
            for attr in ("k1", "k2"):
                old_k = getattr(self, attr).detach()
                parent_idx = [j % old_side for j in range(extra_side)]
                src_rows = old_k[parent_idx].clone()
                noise = torch.randn(src_rows.shape, generator=g, dtype=torch.float32).to(
                    device=old_k.device, dtype=old_k.dtype
                ) * jitter
                setattr(self, attr, nn.Parameter(torch.cat([old_k, src_rows + noise], dim=0)))
            self.side = new_side
        self.n_tiles = new_n_tiles
        return extra_side


class LoRAAdapter(nn.Module):
    """Zero-initialized low-rank Q/V attention adapter preserving Day-0 trunk identity."""

    def __init__(self, in_dim: int, out_dim: int, rank: int) -> None:
        super().__init__()
        self.a = nn.Linear(in_dim, rank, bias=False)
        self.b = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.a.weight, std=0.02)
        nn.init.zeros_(self.b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


def _quantize_tile_weights(state: dict[str, torch.Tensor], bits: int = 8) -> dict:
    """Quantize large 2D weight tensors to per-row INT8 (`bits=8`) or group-64 packed INT4 (`bits=4`)."""
    out: dict = {}
    for k, v in state.items():
        t = v.detach().cpu()
        if t.ndim == 2 and t.numel() >= 1024 and bits in (4, 8):
            t_f = t.float()
            if bits == 4:
                rows, cols = t_f.shape
                pad = (-cols) % 64
                if pad:
                    t_f = F.pad(t_f, (0, pad))
                groups = t_f.reshape(-1, 64)
                s = (groups.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8).to(torch.float16)
                s_safe = s.float().clamp(min=1e-8)
                q_u4 = (torch.clamp(torch.round(groups / s_safe), -7, 7).to(torch.int16) + 8).to(torch.uint8)
                q_pairs = q_u4.reshape(-1, 32, 2)
                packed = (q_pairs[..., 0] << 4) | q_pairs[..., 1]
                out[k] = {"__q4__": True, "q": packed, "s": s.squeeze(-1), "shape": tuple(t.shape)}
            else:
                scale_f16 = (t_f.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16)
                scale_safe = scale_f16.float().clamp(min=1e-8)
                q = torch.clamp(torch.round(t_f / scale_safe), -127, 127).to(torch.int8)
                out[k] = {"__q8__": True, "q": q, "s": scale_f16}
        else:
            out[k] = t
    return out


def _dequantize_tile_weights(weights: dict) -> dict[str, torch.Tensor]:
    """Transparently dequantize any INT8 or group-64 packed INT4 entries back to float32."""
    out: dict[str, torch.Tensor] = {}
    for k, v in weights.items():
        if isinstance(v, dict) and v.get("__q4__"):
            q = v["q"]
            hi = ((q >> 4) & 0xF).to(torch.int16)
            lo = (q & 0xF).to(torch.int16)
            unpacked = torch.stack((hi, lo), dim=-1).reshape(q.size(0), 64)
            vals = (unpacked - 8).float() * v["s"].float().unsqueeze(-1)
            rows, cols = v["shape"]
            out[k] = vals.reshape(rows, -1)[:, :cols].contiguous()
        elif isinstance(v, dict) and v.get("__q8__"):
            out[k] = v["q"].float() * v["s"].float()
        else:
            out[k] = v
    return out


class FFNTileCache:
    """Bounded LRU resident cache of `FFNTile`s backed by `L2PageStore`-over-`PackedSlabStore`."""

    def __init__(self, d_model: int, d_ff: int, store: L2PageStore, capacity: int, device: torch.device,
                 mem_rank: int = 32, quantize_slab: bool = False, slab_bits: int = 0) -> None:
        self.d_model, self.d_ff, self.store, self.capacity, self.device = d_model, d_ff, store, capacity, device
        self.mem_rank = mem_rank
        self.quantize_slab = quantize_slab
        self.slab_bits = slab_bits if slab_bits in (4, 8) else (8 if quantize_slab else 0)
        self.tiles: dict[int, FFNTile] = {}
        self.adam: dict[int, dict] = {}
        self.fast_S: dict[int, torch.Tensor] = {}
        self.dirty: set[int] = set()
        self.peak_resident = 0
        self.pin_active: bool = False
        self._pinned: set[int] = set()

    def begin_training_pin(self) -> None:
        self.pin_active = True
        self._pinned.clear()

    def unpin_and_trim(self) -> None:
        self.pin_active = False
        self._pinned.clear()
        while len(self.tiles) > self.capacity:
            self.evict(next(iter(self.tiles)))
        self.peak_resident = max(self.peak_resident, len(self.tiles))

    def get(self, index: int) -> FFNTile:
        if index not in self.tiles:
            if len(self.tiles) >= self.capacity:
                if self.pin_active:
                    victim = next((k for k in self.tiles if k not in self._pinned), None)
                    if victim is not None:
                        self.evict(victim)
                else:
                    self.evict(next(iter(self.tiles)))
            tile = FFNTile(self.d_model, self.d_ff, seed=20000 + index, mem_rank=self.mem_rank)
            if self.store.has(index):
                rec = self.store.load(index, self.device)
                tile.load_state_dict(_dequantize_tile_weights(rec["weights"]), strict=False)
                self.adam[index] = rec["adam"]
            else:
                self.adam[index] = fresh_ffn_adam(self.mem_rank)
            tile.to(self.device)
            if index in self.fast_S and tile.S is not None:
                tile.S = self.fast_S[index].to(device=self.device, dtype=tile.S.dtype).clone()
            self.tiles[index] = tile
            if not self.pin_active:
                self.peak_resident = max(self.peak_resident, len(self.tiles))
        if self.pin_active:
            self._pinned.add(index)
        self.tiles[index] = self.tiles.pop(index)
        return self.tiles[index]

    def reset_memory(self) -> None:
        self.fast_S.clear()
        for t in self.tiles.values():
            t.reset_memory()

    def detach_memory(self) -> None:
        for t in self.tiles.values():
            t.detach_memory()

    def evict(self, index: int) -> None:
        t = self.tiles.get(index)
        if t is not None and t.S is not None and bool(torch.count_nonzero(t.S).item() > 0):
            self.fast_S[index] = t.S.detach().cpu()
        if index in self.dirty and t is not None:
            weights = _quantize_tile_weights(t.state_dict(), bits=self.slab_bits) if self.slab_bits in (4, 8) else cpu_state(t.state_dict())
            self.store.save(index, {"weights": weights, "adam": cpu_adam(self.adam[index]), "seed": t.seed})
        self.dirty.discard(index)
        self.adam.pop(index, None)
        self.tiles.pop(index, None)

    def flush(self) -> None:
        for idx in list(self.tiles):
            self.evict(idx)
        self.store.flush()


class MountedFFNPack:
    """One mounted pure-FFN specialist pack spanning `cfg.hook_layers` with per-layer routers & slab store."""

    def __init__(self, pack_dir: Path, cfg: UpcyclePackConfig, device: torch.device,
                 resident_tiles: int = 8, l2_tiles: int = 16, trunk_layers: nn.ModuleList | None = None) -> None:
        self.pack_dir, self.cfg, self.device = pack_dir, cfg, device
        backing = PackedSlabStore(pack_dir)
        store = L2PageStore(pack_dir, l2_capacity=l2_tiles, backing=backing)
        self.cache = FFNTileCache(
            cfg.d_model, cfg.d_ff, store, capacity=resident_tiles, device=device,
            mem_rank=cfg.mem_rank, quantize_slab=cfg.quantize_slab, slab_bits=cfg.slab_bits,
        )
        if cfg.use_product_key:
            self.routers = nn.ModuleDict(
                {str(l): ProductKeyTileRouter(cfg.d_model, cfg.tiles_per_layer) for l in cfg.hook_layers}
            ).to(device)
            self.router_adam = {str(l): {"step": 0, "names": ["q1", "q2", "k1", "k2"]} for l in cfg.hook_layers}
        else:
            self.routers = nn.ModuleDict(
                {str(l): nn.Linear(cfg.d_model, cfg.tiles_per_layer, bias=False) for l in cfg.hook_layers}
            ).to(device)
            self.router_adam = {str(l): {"step": 0, "names": ["w"]} for l in cfg.hook_layers}
        self.pack_gates = nn.ModuleDict({str(l): nn.Linear(cfg.d_model, 1, bias=True) for l in cfg.hook_layers}).to(device)
        self.pack_gate_adam = {str(l): {"step": 0, "names": ["w", "b"]} for l in cfg.hook_layers}
        self.router_bias: dict[str, torch.Tensor] = {
            str(l): torch.zeros(cfg.tiles_per_layer, device=device) for l in cfg.hook_layers
        }
        self._layer_load_counts: dict[str, torch.Tensor] = {}
        self._layer_load_tokens: dict[str, int] = {}
        for g in self.pack_gates.values():
            nn.init.zeros_(g.weight)
            nn.init.constant_(g.bias, 2.0)
        self.qv_adapters = nn.ModuleDict()
        self.qv_adam: dict[str, dict] = {}
        if cfg.attn_lora_rank > 0 and trunk_layers is not None:
            for l in cfg.hook_layers:
                attn = getattr(trunk_layers[l], "self_attn", None)
                if attn is not None and hasattr(attn, "q_proj") and hasattr(attn, "v_proj"):
                    for tag, proj in (("q", attn.q_proj), ("v", attn.v_proj)):
                        key = f"{l}_{tag}"
                        self.qv_adapters[key] = LoRAAdapter(proj.in_features, proj.out_features, cfg.attn_lora_rank).to(device)
                        self.qv_adam[key] = {"step": 0, "names": ["a", "b"]}
        r_path = pack_dir / "routers.pt"
        if r_path.exists():
            rec = torch.load(r_path, map_location=device, weights_only=True)
            self.routers.load_state_dict(rec["routers"], strict=False)
            if "adam" in rec:
                self.router_adam = rec["adam"]
            if rec.get("pack_gates"):
                self.pack_gates.load_state_dict(rec["pack_gates"], strict=False)
            if rec.get("pack_gate_adam"):
                self.pack_gate_adam = rec["pack_gate_adam"]
            if "qv_adapters" in rec and len(self.qv_adapters) > 0:
                self.qv_adapters.load_state_dict(rec["qv_adapters"], strict=False)
            if "qv_adam" in rec:
                self.qv_adam = rec["qv_adam"]
            if rec.get("router_bias"):
                for l_key, b in rec["router_bias"].items():
                    if l_key in self.router_bias and b.shape == self.router_bias[l_key].shape:
                        self.router_bias[l_key] = b.to(device=device, dtype=self.router_bias[l_key].dtype)
        else:
            if not cfg.use_product_key:
                for r in self.routers.values():
                    nn.init.normal_(r.weight, std=0.02)

    def tile_id(self, layer_idx: int, local_k: int) -> int:
        pos = self.cfg.hook_layers.index(layer_idx)
        return pos * self.cfg.layer_stride + local_k

    @torch.no_grad()
    def spawn_tiles(self, extra_per_layer: int = 2, jitter: float = 1e-3, seed: int = 7) -> int:
        """Dynamically expand `cfg.tiles_per_layer` by `extra_per_layer` across all `cfg.hook_layers`.

        Preserves existing router rows, per-row INT8/FP32 router Adam moments, and `PackedSlabStore`
        tile IDs (via `cfg.layer_stride`), initializing new router rows from existing rows + `jitter`.
        Returns the updated `tiles_per_layer`.
        """
        if extra_per_layer <= 0:
            raise ValueError(f"extra_per_layer ({extra_per_layer}) must be positive")
        old_k = self.cfg.tiles_per_layer
        new_k = old_k + extra_per_layer
        if new_k > self.cfg.layer_stride:
            raise ValueError(f"Expanded tiles_per_layer ({new_k}) exceeds layer_stride ({self.cfg.layer_stride})")
        g = torch.Generator(device="cpu").manual_seed(seed)
        for l in self.cfg.hook_layers:
            l_key = str(l)
            if self.cfg.use_product_key:
                pk_router = self.routers[l_key]
                assert isinstance(pk_router, ProductKeyTileRouter)
                extra_side = pk_router.expand(new_k, jitter=jitter, seed=seed + l)
                if extra_side > 0:
                    st = self.router_adam.get(l_key)
                    if st is not None:
                        for k_name in ("k1", "k2"):
                            if k_name in st:
                                m_old, v_old = st[k_name]
                                st[k_name] = (_grow_router_moment(m_old, extra_side), _grow_router_moment(v_old, extra_side))
            else:
                old_w = self.routers[l_key].weight.detach()
                order = torch.argsort(old_w.norm(dim=-1), descending=True)
                parent_idx = [int(order[j % old_k].item()) for j in range(extra_per_layer)]
                src_rows = old_w[parent_idx].clone()
                noise = torch.randn(src_rows.shape, generator=g, dtype=torch.float32).to(
                    device=old_w.device, dtype=old_w.dtype
                ) * jitter
                full_w = torch.cat([old_w, src_rows + noise], dim=0)
                new_router = nn.Linear(self.cfg.d_model, new_k, bias=False).to(device=old_w.device, dtype=old_w.dtype)
                new_router.weight.copy_(full_w)
                self.routers[l_key] = new_router

                st = self.router_adam.get(l_key)
                if st is not None and "w" in st:
                    m_old, v_old = st["w"]
                    st["w"] = (_grow_router_moment(m_old, extra_per_layer), _grow_router_moment(v_old, extra_per_layer))
            old_b = self.router_bias[l_key]
            pad_b = torch.zeros(extra_per_layer, dtype=old_b.dtype, device=old_b.device)
            self.router_bias[l_key] = torch.cat([old_b, pad_b], dim=0)
        self.cfg = replace(self.cfg, tiles_per_layer=new_k)
        return new_k

    def reset_load_stats(self) -> None:
        self._layer_load_counts.clear()
        self._layer_load_tokens.clear()

    @torch.no_grad()
    def update_router_bias(self, gamma: float = 1e-3) -> None:
        for l_key, counts in self._layer_load_counts.items():
            total = self._layer_load_tokens.get(l_key, 0)
            if total <= 0 or l_key not in self.router_bias:
                continue
            actual_load = counts / float(total)
            target_load = 1.0 / float(self.cfg.tiles_per_layer)
            self.router_bias[l_key].add_(gamma * torch.sign(target_load - actual_load))
        self.reset_load_stats()

    def forward_layer(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        """Compute additive specialist FFN delta for `hidden` [B, T, D] at `layer_idx`."""
        l_key = str(layer_idx)
        router = self.routers[l_key]
        logits = router(hidden)  # [B, T, K]
        k = min(self.cfg.top_k, self.cfg.tiles_per_layer)
        sel_logits = logits + self.router_bias[l_key].to(device=logits.device, dtype=logits.dtype)
        _, idx = sel_logits.topk(k, dim=-1)
        vals = logits.gather(-1, idx)
        gates = F.softmax(vals, dim=-1)  # [B, T, k]
        if self.cache.pin_active:
            counts = torch.bincount(idx.reshape(-1), minlength=self.cfg.tiles_per_layer).to(
                device=self.router_bias[l_key].device, dtype=torch.float32
            )
            if l_key in self._layer_load_counts:
                self._layer_load_counts[l_key] = self._layer_load_counts[l_key] + counts
                self._layer_load_tokens[l_key] += int(idx.numel())
            else:
                self._layer_load_counts[l_key] = counts
                self._layer_load_tokens[l_key] = int(idx.numel())
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_idx = idx.reshape(-1, k)
        flat_g = gates.reshape(-1, k)
        delta = torch.zeros_like(flat_h)
        for local_k in torch.unique(flat_idx).tolist():
            mask = flat_idx == local_k
            rows = mask.any(dim=-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            g_w = (flat_g[rows] * mask[rows].to(flat_g.dtype)).sum(dim=-1, keepdim=True)
            t_out = self.cache.get(self.tile_id(layer_idx, int(local_k)))(flat_h[rows])
            delta = delta.index_add(0, rows, t_out * g_w)
        gate = torch.sigmoid(self.pack_gates[l_key](hidden.mean(dim=1, keepdim=True)))  # [B, 1, 1]
        return delta.view_as(hidden) * gate

    def save(self) -> None:
        self.pack_dir.mkdir(parents=True, exist_ok=True)
        self.cache.flush()
        (self.pack_dir / "manifest.json").write_text(json.dumps(vars(self.cfg), indent=2), encoding="utf-8")
        torch.save({
            "routers": {k: v.detach().cpu() for k, v in self.routers.state_dict().items()},
            "adam": {l: cpu_adam(st) for l, st in self.router_adam.items()},
            "router_bias": {k: v.detach().cpu() for k, v in self.router_bias.items()},
            "pack_gates": {k: v.detach().cpu() for k, v in self.pack_gates.state_dict().items()},
            "pack_gate_adam": {l: cpu_adam(st) for l, st in self.pack_gate_adam.items()},
            "qv_adapters": {k: v.detach().cpu() for k, v in self.qv_adapters.state_dict().items()},
            "qv_adam": {k: cpu_adam(st) for k, st in self.qv_adam.items()},
        }, self.pack_dir / "routers.pt")


def _get_transformer_layers(trunk: nn.Module) -> nn.ModuleList:
    if hasattr(trunk, "model") and hasattr(trunk.model, "layers"):
        return trunk.model.layers
    if hasattr(trunk, "transformer") and hasattr(trunk.transformer, "h"):
        return trunk.transformer.h
    if hasattr(trunk, "layers"):
        return trunk.layers
    raise ValueError("Unsupported trunk architecture: expected `.model.layers`, `.transformer.h`, or `.layers`")


class _QuantizedLinearFn(torch.autograd.Function):
    """Differentiable input-gradient bridge for frozen dynamically-quantized INT8 linear layers."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, qmod: nn.Module) -> torch.Tensor:
        ctx.qmod = qmod
        return qmod(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w = ctx.qmod.weight().dequantize().to(dtype=grad_out.dtype, device=grad_out.device)
        return grad_out.matmul(w), None


class _DiffDynamicLinear(nn.Module):
    """Thin wrapper around a dynamically quantized INT8 Linear that preserves input autograd & hook compatibility."""

    def __init__(self, qmod: nn.Module) -> None:
        super().__init__()
        self.qmod = qmod
        self.in_features: int = int(getattr(qmod, "in_features"))
        self.out_features: int = int(getattr(qmod, "out_features"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _QuantizedLinearFn.apply(x, self.qmod)
        return self.qmod(x)


def quantize_frozen_trunk(trunk: nn.Module) -> nn.Module:
    """Dynamically quantize a frozen CPU trunk's `nn.Linear` layers to INT8 (~2x less CPU RAM) while keeping autograd."""
    trunk = trunk.cpu().eval()
    q_fn = getattr(getattr(torch, "ao", None), "quantization", None)
    quantize_dynamic = getattr(q_fn, "quantize_dynamic", None) or torch.quantization.quantize_dynamic
    q_trunk = quantize_dynamic(trunk, {nn.Linear}, dtype=torch.qint8)

    dyn_types: list[type] = []
    for mod_path in (
        getattr(getattr(getattr(torch, "ao", None), "nn", None), "quantized", None),
        getattr(getattr(torch, "nn", None), "quantized", None),
    ):
        dyn = getattr(mod_path, "dynamic", None)
        lin_cls = getattr(dyn, "Linear", None)
        if lin_cls is not None:
            dyn_types.append(lin_cls)
    dyn_tuple = tuple(dyn_types)

    def _wrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if dyn_tuple and isinstance(child, dyn_tuple):
                setattr(module, name, _DiffDynamicLinear(child))
            else:
                _wrap(child)

    _wrap(q_trunk)
    return q_trunk


class UpcycledTiledCoder:
    """Frozen pretrained coder trunk + N co-mounted pure-FFN Specialist Tile Packs."""

    def __init__(self, trunk: nn.Module, tokenizer=None, device: torch.device | None = None) -> None:
        self.device = device or next(trunk.parameters()).device
        self.trunk = trunk.to(self.device).eval()
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.layers = _get_transformer_layers(self.trunk)
        self.packs: list[MountedFFNPack] = []
        self._handles: list = []

    def mount_pack(self, pack_dir: Path, resident_tiles: int = 8, l2_tiles: int = 16) -> MountedFFNPack:
        raw = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        legacy_ids = "layer_stride" not in raw
        raw["hook_layers"] = tuple(raw["hook_layers"])
        cfg = UpcyclePackConfig(**{k: raw[k] for k in UpcyclePackConfig.__dataclass_fields__ if k in raw})
        pack = MountedFFNPack(pack_dir, cfg, self.device, resident_tiles=resident_tiles, l2_tiles=l2_tiles, trunk_layers=self.layers)
        if legacy_ids and isinstance(pack.cache.store.backing, PackedSlabStore):
            slab = pack.cache.store.backing
            old_k = cfg.tiles_per_layer
            max_legacy = len(cfg.hook_layers) * old_k
            if slab.index and all(0 <= int(k) < max_legacy for k in slab.index):
                slab.index = {
                    str((int(k) // old_k) * cfg.layer_stride + (int(k) % old_k)): v
                    for k, v in slab.index.items()
                }
        self.packs.append(pack)
        self._rebind_hooks()
        return pack

    def reset_memory(self) -> None:
        for p in self.packs:
            p.cache.reset_memory()

    def detach_memory(self) -> None:
        for p in self.packs:
            p.cache.detach_memory()

    def unmount_all(self, save: bool = False) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if save:
            for p in self.packs:
                p.save()
        self.packs.clear()

    def _rebind_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        hooked_layers = sorted({l for p in self.packs for l in p.cfg.hook_layers})
        for l_idx in hooked_layers:
            def _make_hook(li: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    delta = torch.zeros_like(h)
                    for pack in self.packs:
                        if li in pack.cfg.hook_layers:
                            delta = delta + pack.forward_layer(li, h)
                    h_new = h + delta
                    return (h_new, *out[1:]) if isinstance(out, tuple) else h_new
                return _hook
            self._handles.append(self.layers[l_idx].register_forward_hook(_make_hook(l_idx)))
            attn = getattr(self.layers[l_idx], "self_attn", None)
            if attn is not None and hasattr(attn, "q_proj") and hasattr(attn, "v_proj"):
                for tag, proj in (("q", attn.q_proj), ("v", attn.v_proj)):
                    key = f"{l_idx}_{tag}"
                    if any(key in p.qv_adapters for p in self.packs):
                        def _make_qv(k_str: str):
                            def _qv_hook(_m, inp, out):
                                x_in = inp[0]
                                d_qv = torch.zeros_like(out)
                                for pk in self.packs:
                                    if k_str in pk.qv_adapters:
                                        d_qv = d_qv + pk.qv_adapters[k_str](x_in)
                                return out + d_qv
                            return _qv_hook
                        self._handles.append(proj.register_forward_hook(_make_qv(key)))

    def _step_from_loss(
        self,
        loss: torch.Tensor,
        lr: float,
        weight_decay: float,
        quantized_adam: bool,
        grad_clip: float,
    ) -> int:
        """Compute gradients from `loss`, clip, and step all active mounted specialist parameters."""
        active_tiles: list[tuple[MountedFFNPack, int, FFNTile]] = []
        active_routers: list[tuple[MountedFFNPack, str, list[torch.Tensor]]] = []
        active_pack_gates: list[tuple[MountedFFNPack, str, nn.Linear]] = []
        active_qv: list[tuple[MountedFFNPack, str, LoRAAdapter]] = []
        params: list[torch.Tensor] = []
        for pack in self.packs:
            for tid, tile in list(pack.cache.tiles.items()):
                active_tiles.append((pack, tid, tile))
                params.extend(ffn_tile_params(tile))
        for pack in self.packs:
            for l_key, r_mod in pack.routers.items():
                r_params = r_mod.router_params() if isinstance(r_mod, ProductKeyTileRouter) else [r_mod.weight]
                active_routers.append((pack, l_key, r_params))
                params.extend(r_params)
        for pack in self.packs:
            for l_key, g_mod in pack.pack_gates.items():
                active_pack_gates.append((pack, l_key, g_mod))
                params.extend([g_mod.weight, g_mod.bias])
        for pack in self.packs:
            for qv_key, qv_mod in pack.qv_adapters.items():
                active_qv.append((pack, qv_key, qv_mod))
                params.extend([qv_mod.a.weight, qv_mod.b.weight])

        grads = torch.autograd.grad(loss, params, allow_unused=True)
        if grad_clip > 0.0:
            grad_params: list[torch.Tensor] = []
            for p, g in zip(params, grads):
                if g is not None:
                    p.grad = g
                    grad_params.append(p)
            if grad_params:
                torch.nn.utils.clip_grad_norm_(grad_params, grad_clip)
            grads = tuple(p.grad if g is not None else None for p, g in zip(params, grads))
            for p in grad_params:
                p.grad = None

        cur = 0
        updated_tiles = 0
        for pack, tid, tile in active_tiles:
            tp = ffn_tile_params(tile)
            tg = grads[cur : cur + len(tp)]
            cur += len(tp)
            if any(g is not None for g in tg):
                g_clean = [g if g is not None else torch.zeros_like(p) for g, p in zip(tg, tp)]
                adam_step(tp, g_clean, pack.cache.adam[tid], lr, weight_decay, quantized=quantized_adam, max_grad_norm=grad_clip)
                pack.cache.dirty.add(tid)
                updated_tiles += 1
        for pack, l_key, r_params in active_routers:
            r_grads = grads[cur : cur + len(r_params)]
            cur += len(r_params)
            if any(g is not None for g in r_grads):
                g_clean = [g if g is not None else torch.zeros_like(p) for g, p in zip(r_grads, r_params)]
                adam_step(r_params, g_clean, pack.router_adam[l_key], lr, weight_decay, quantized=quantized_adam, max_grad_norm=grad_clip)
        for pack, l_key, g_mod in active_pack_gates:
            gw, gb = grads[cur], grads[cur + 1]
            cur += 2
            if gw is not None or gb is not None:
                g_clean = [gw if gw is not None else torch.zeros_like(g_mod.weight),
                           gb if gb is not None else torch.zeros_like(g_mod.bias)]
                adam_step([g_mod.weight, g_mod.bias], g_clean, pack.pack_gate_adam[l_key], lr, weight_decay,
                          quantized=quantized_adam, max_grad_norm=grad_clip)
        for pack, qv_key, qv_mod in active_qv:
            ga, gb = grads[cur], grads[cur + 1]
            cur += 2
            if ga is not None or gb is not None:
                g_clean = [ga if ga is not None else torch.zeros_like(qv_mod.a.weight),
                           gb if gb is not None else torch.zeros_like(qv_mod.b.weight)]
                adam_step([qv_mod.a.weight, qv_mod.b.weight], g_clean, pack.qv_adam[qv_key], lr, weight_decay,
                          quantized=quantized_adam, max_grad_norm=grad_clip)
        return updated_tiles

    def train_step(self, input_ids: torch.Tensor, lr: float = 5e-4, weight_decay: float = 0.01,
                   quantized_adam: bool = True, grad_clip: float = 1.0,
                   surprise_threshold: float = 0.0, reset_mem: bool = True) -> dict:
        """One bounded-memory continual step updating ONLY mounted specialist FFN tiles + routers (trunk frozen)."""
        if not self.packs:
            raise RuntimeError("Mount at least one specialist pack before calling train_step().")
        if reset_mem:
            self.reset_memory()
        input_ids = input_ids.to(self.device)
        for p in self.packs:
            p.cache.begin_training_pin()
            p.reset_load_stats()
        skipped = False
        updated_tiles = 0
        try:
            out = self.trunk(input_ids=input_ids)
            logits = out.logits if hasattr(out, "logits") else out
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))
            loss_val = float(loss.detach())
            if surprise_threshold > 0.0 and loss_val < surprise_threshold:
                skipped = True
                for p in self.packs:
                    p.reset_load_stats()
            else:
                updated_tiles = self._step_from_loss(loss, lr, weight_decay, quantized_adam, grad_clip)
                for p in self.packs:
                    p.update_router_bias()
        finally:
            for p in self.packs:
                p.cache.unpin_and_trim()
        peak_res = max(p.cache.peak_resident for p in self.packs)
        if reset_mem:
            self.reset_memory()
        else:
            self.detach_memory()
        return {"loss": loss_val, "updated_tiles": updated_tiles, "skipped": skipped, "peak_resident": peak_res}

    def train_episode_step(
        self,
        chunk1: torch.Tensor,
        chunk2: torch.Tensor,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        quantized_adam: bool = True,
        grad_clip: float = 1.0,
    ) -> dict:
        """2-chunk episodic BPTT step: populate Householder `S_tile` on `chunk1`, then backprop `chunk2`'s loss through `S_tile`."""
        if not self.packs:
            raise RuntimeError("Mount at least one specialist pack before calling train_episode_step().")
        self.reset_memory()
        chunk1 = chunk1.to(self.device)
        chunk2 = chunk2.to(self.device)
        for p in self.packs:
            p.cache.begin_training_pin()
            p.reset_load_stats()
        try:
            self.trunk(input_ids=chunk1)
            out2 = self.trunk(input_ids=chunk2)
            logits2 = out2.logits if hasattr(out2, "logits") else out2
            loss = F.cross_entropy(logits2[:, :-1].reshape(-1, logits2.size(-1)), chunk2[:, 1:].reshape(-1))
            loss_val = float(loss.detach())
            updated_tiles = self._step_from_loss(loss, lr, weight_decay, quantized_adam, grad_clip)
            for p in self.packs:
                p.update_router_bias()
        finally:
            for p in self.packs:
                p.cache.unpin_and_trim()
        peak_res = max(p.cache.peak_resident for p in self.packs)
        self.reset_memory()
        return {"loss": loss_val, "updated_tiles": updated_tiles, "peak_resident": peak_res}

    @torch.no_grad()
    def ingest_long_context(
        self,
        input_ids: torch.Tensor,
        window: int = 1024,
        stride: int = 512,
        auto_spawn_every_chunks: int = 0,
    ) -> dict:
        """Stream an arbitrarily long `[1, L]` sequence in sliding windows through the frozen trunk + mounted packs
        to populate `S_tile` Householder fast-weight memory, optionally calling `pack.spawn_tiles(2)` on the fly."""
        if not self.packs:
            raise RuntimeError("Mount at least one specialist pack before calling ingest_long_context().")
        if window <= 0 or stride <= 0:
            raise ValueError(f"window ({window}) and stride ({stride}) must be positive")
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        seq_len = int(input_ids.size(1))
        if seq_len == 0:
            return {
                "tokens": 0, "chunks": 0, "spawn_events": 0, "spawned_tiles": 0,
                "tiles_per_layer": [p.cfg.tiles_per_layer for p in self.packs],
                "active_memory_tiles": 0, "mean_s_norm": 0.0,
            }

        chunks = 0
        spawn_events = 0
        spawned_tiles = 0
        pos = 0
        while True:
            end = min(pos + window, seq_len)
            chunk = input_ids[:, pos:end].to(self.device)
            self.trunk(input_ids=chunk)
            chunks += 1
            if auto_spawn_every_chunks > 0 and chunks % auto_spawn_every_chunks == 0:
                for pack in self.packs:
                    pack.spawn_tiles(2, seed=7 + pack.cfg.tiles_per_layer)
                    spawned_tiles += 2 * len(pack.cfg.hook_layers)
                spawn_events += 1
            if end >= seq_len:
                break
            pos += stride

        s_norms: list[float] = []
        for pack in self.packs:
            merged_s: dict[int, torch.Tensor] = dict(pack.cache.fast_S)
            for tid, tile in pack.cache.tiles.items():
                if tile.S is not None:
                    merged_s[tid] = tile.S
            for s_mat in merged_s.values():
                nrm = float(s_mat.norm().item())
                if nrm > 0.0:
                    s_norms.append(nrm)
        return {
            "tokens": seq_len,
            "chunks": chunks,
            "spawn_events": spawn_events,
            "spawned_tiles": spawned_tiles,
            "tiles_per_layer": [p.cfg.tiles_per_layer for p in self.packs],
            "active_memory_tiles": len(s_norms),
            "mean_s_norm": (sum(s_norms) / len(s_norms)) if s_norms else 0.0,
        }

    @torch.no_grad()
    def generate_code(self, prompt: str, max_new_tokens: int = 96, temperature: float = 0.0) -> str:
        assert self.tokenizer is not None, "Tokenizer required for generate_code()"
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen = self.trunk.generate(
            **enc, max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=(temperature if temperature > 0.0 else None),
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(gen[0][enc["input_ids"].size(1) :], skip_special_tokens=True)


def init_upcycle_pack(pack_dir: Path, name: str, base_model: str, d_model: int, d_ff: int,
                      hook_layers: tuple[int, ...], tiles_per_layer: int = 4, top_k: int = 2,
                      mem_rank: int = 32, attn_lora_rank: int = 16, layer_stride: int = 10000,
                      use_product_key: bool = False, quantize_slab: bool = False,
                      slab_bits: int = 0) -> UpcyclePackConfig:
    pack_dir.mkdir(parents=True, exist_ok=True)
    cfg = UpcyclePackConfig(
        name=name, base_model=base_model, d_model=d_model, d_ff=d_ff,
        hook_layers=hook_layers, tiles_per_layer=tiles_per_layer, top_k=top_k,
        mem_rank=mem_rank, attn_lora_rank=attn_lora_rank, layer_stride=layer_stride,
        use_product_key=use_product_key, quantize_slab=quantize_slab, slab_bits=slab_bits,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (pack_dir / "manifest.json").write_text(json.dumps(vars(cfg), indent=2), encoding="utf-8")
    return cfg


def run_continual_train(
    coder: UpcycledTiledCoder,
    token_ids: torch.Tensor,
    steps: int = 20,
    seq_len: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    auto_spawn: int = 0,
    seed: int = 7,
    log_every: int = 0,
    surprise_gate: float = 0.0,
    grad_clip: float = 1.0,
    episodic: bool = False,
) -> dict:
    """Run `steps` of bounded-memory continual specialist training over `token_ids` `[1, N]`."""
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    n_tok = int(token_ids.size(1))
    min_tok = 4 if episodic else 2
    if n_tok < min_tok:
        raise ValueError(f"Training corpus must contain at least {min_tok} tokens (got {n_tok})")
    g = torch.Generator(device="cpu").manual_seed(seed)
    losses: list[float] = []
    ema_loss: float | None = None
    skipped_steps = 0
    spawned = 0
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        if episodic:
            if n_tok < 2 * seq_len:
                mid = n_tok // 2
                chunk1, chunk2 = token_ids[:, :mid], token_ids[:, mid:]
            else:
                start = int(torch.randint(0, n_tok - 2 * seq_len + 1, (1,), generator=g).item())
                chunk1 = token_ids[:, start : start + seq_len]
                chunk2 = token_ids[:, start + seq_len : start + 2 * seq_len]
            m = coder.train_episode_step(chunk1, chunk2, lr=lr, weight_decay=weight_decay, grad_clip=grad_clip)
        else:
            if n_tok <= seq_len:
                batch = token_ids
            else:
                off = int(torch.randint(0, n_tok - seq_len + 1, (1,), generator=g).item())
                batch = token_ids[:, off : off + seq_len]
            thresh = (surprise_gate * ema_loss) if (surprise_gate > 0.0 and step > 2 and ema_loss is not None) else 0.0
            m = coder.train_step(batch, lr=lr, weight_decay=weight_decay, grad_clip=grad_clip, surprise_threshold=thresh)
        losses.append(m["loss"])
        ema_loss = m["loss"] if ema_loss is None else (0.9 * ema_loss + 0.1 * m["loss"])
        if m.get("skipped"):
            skipped_steps += 1
        if auto_spawn > 0 and step % auto_spawn == 0:
            for pack in coder.packs:
                pack.spawn_tiles(2, seed=seed + step + pack.cfg.tiles_per_layer)
                spawned += 2 * len(pack.cfg.hook_layers)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            tpl = ",".join(str(p.cfg.tiles_per_layer) for p in coder.packs)
            print(
                f"[train {step}/{steps} | loss={m['loss']:.4f} | updated_tiles={m['updated_tiles']} "
                f"| skipped={skipped_steps} | tiles/layer={tpl} | {time.monotonic() - t0:.2f}s]"
            )
    for pack in coder.packs:
        pack.save()
    return {
        "steps": steps,
        "skipped_steps": skipped_steps,
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "spawned_tiles": spawned,
        "tiles_per_layer": [p.cfg.tiles_per_layer for p in coder.packs],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tiled-MoE Upcycling CLI (frozen open coder trunk + paged FFN specialist packs).")
    p.add_argument("mode", nargs="?", choices=("infer", "train", "ingest"), default=None,
                   help="Optional mode subcommand ('infer', 'train', or 'ingest').")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--prompt", default="def binary_search(arr, target):\n")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--device", default="auto")
    p.add_argument("--train-corpus", type=Path, default=None,
                   help="UTF-8 text/code corpus path for continual specialist training.")
    p.add_argument("--steps", type=int, default=20, help="Number of continual specialist training steps.")
    p.add_argument("--seq-len", type=int, default=256, help="Token chunk length per continual training step.")
    p.add_argument("--lr", type=float, default=5e-4, help="Specialist AdamW learning rate.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm for specialist pack parameters.")
    p.add_argument("--surprise-gate", type=float, default=0.0,
                   help="EMA surprise-gate multiplier (>0 skips backward when loss < gate * ema_loss after step 2).")
    p.add_argument("--auto-spawn", type=int, default=0,
                   help="Dynamically spawn +2 tiles/layer every N train steps (or ingest chunks).")
    p.add_argument("--ingest-file", type=Path, default=None,
                   help="Optional long-context file to stream into Householder fast-weight memory before generation.")
    p.add_argument("--window", type=int, default=1024, help="Sliding window size for long-context ingestion.")
    p.add_argument("--stride", type=int, default=512, help="Sliding window stride for long-context ingestion.")
    p.add_argument("--resident-tiles", type=int, default=8)
    p.add_argument("--l2-tiles", type=int, default=16)
    p.add_argument("--product-key", action="store_true",
                   help="Use O(sqrt(N)) Product-Key tile routing for newly initialized packs.")
    p.add_argument("--quantize-slab", action="store_true",
                   help="Quantize dormant 2D tile weights to per-row FP16-scaled INT8 inside tiles.slab.")
    p.add_argument("--slab-bits", type=int, choices=(0, 4, 8), default=0,
                   help="Disk slab weight quantization bit-width (0=FP32, 8=INT8, 4=group-64 packed INT4).")
    p.add_argument("--quantize-trunk", action="store_true",
                   help="Apply dynamic INT8 quantization to the frozen trunk on CPU (~2x less RAM).")
    p.add_argument("--episodic", action="store_true",
                   help="Use 2-chunk episodic cross-window BPTT through Householder fast-weight memory S.")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    if args.mode == "train" and args.train_corpus is None:
        p.error("--train-corpus is required when mode is 'train'")
    if args.mode == "ingest" and args.ingest_file is None:
        p.error("--ingest-file is required when mode is 'ingest'")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = detect_hardware(preferred_device=args.device)
    dev = torch.device(hw.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    trunk = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    if args.quantize_trunk:
        trunk = quantize_frozen_trunk(trunk)
        dev = torch.device("cpu")
    coder = UpcycledTiledCoder(trunk, tokenizer=tok, device=dev)
    if not (args.pack / "manifest.json").exists():
        n_layers = len(coder.layers)
        hooks = tuple(range(max(0, n_layers - 4), n_layers))
        init_upcycle_pack(args.pack, args.pack.name, args.model, trunk.config.hidden_size,
                          min(1024, trunk.config.intermediate_size // 4), hooks,
                          use_product_key=args.product_key, quantize_slab=args.quantize_slab,
                          slab_bits=args.slab_bits)
    coder.mount_pack(args.pack, resident_tiles=args.resident_tiles, l2_tiles=args.l2_tiles)

    if args.train_corpus is not None:
        text_corpus = args.train_corpus.read_text(encoding="utf-8", errors="replace")
        corpus_ids = tok(text_corpus, return_tensors="pt")["input_ids"]
        summary = run_continual_train(
            coder, corpus_ids, steps=args.steps, seq_len=args.seq_len, lr=args.lr,
            weight_decay=args.weight_decay, auto_spawn=args.auto_spawn, seed=args.seed,
            log_every=max(1, args.steps // 5), surprise_gate=args.surprise_gate, grad_clip=args.grad_clip,
            episodic=args.episodic,
        )
        print(json.dumps(summary))
        if args.mode == "train":
            return

    if args.ingest_file is not None:
        long_text = args.ingest_file.read_text(encoding="utf-8", errors="replace")
        long_ids = tok(long_text, return_tensors="pt")["input_ids"]
        ing = coder.ingest_long_context(
            long_ids, window=args.window, stride=args.stride, auto_spawn_every_chunks=args.auto_spawn,
        )
        print(json.dumps(ing))

    t0 = time.monotonic()
    text = coder.generate_code(args.prompt, max_new_tokens=args.max_new)
    print(f"[{hw.device} | {time.monotonic() - t0:.2f}s | model={args.model} | pack={args.pack.name}]")
    print(args.prompt + text)


if __name__ == "__main__":
    main()
