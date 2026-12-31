"""Paged optimizer state: per-tile Adam on disk, 8-bit quantized moments, packed slabs, and LRU resident cache."""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Tile, TilesConfig


def _quantize_int8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | float]:
    """Per-row symmetric INT8 absmax quantization with FP32 scales (avoids FP16 subnormal underflow)."""
    if t.ndim >= 2:
        scale = t.abs().amax(dim=-1, keepdim=True) / 127.0
        q = torch.where(scale > 0, torch.clamp(torch.round(t / scale.clamp(min=1e-30)), -127, 127), torch.zeros_like(t)).to(torch.int8)
        return q, scale.to(torch.float32)
    scale = float(t.abs().max().item()) / 127.0
    if scale == 0.0:
        return torch.zeros(t.shape, dtype=torch.int8, device=t.device), 0.0
    return torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8), scale


def _quantize_v_int8(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | float]:
    """Per-row unsigned INT8 quantization of sqrt(v) with FP32 scales and q>=1 floor for nonzero entries."""
    s = v.clamp(min=0.0).sqrt()
    if s.ndim >= 2:
        scale = s.amax(dim=-1, keepdim=True) / 127.0
        q = torch.where(scale > 0, torch.clamp(torch.round(s / scale.clamp(min=1e-30)), 0, 127), torch.zeros_like(s)).to(torch.int8)
        # Never round a nonzero second moment to 0 (prevents m / eps Adam step explosions).
        q = torch.where((s > 0) & (q == 0), torch.ones_like(q), q)
        return q, (-scale).to(torch.float32)  # negative scale tags sqrt-v encoding
    scale = float(s.max().item()) / 127.0
    if scale == 0.0:
        return torch.zeros(v.shape, dtype=torch.int8, device=v.device), 0.0
    q = torch.clamp(torch.round(s / scale), 0, 127).to(torch.int8)
    q = torch.where((s > 0) & (q == 0), torch.ones_like(q), q)
    return q, -scale


def _dequantize_int8(q: torch.Tensor, scale: torch.Tensor | float, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(scale, torch.Tensor):
        sc = scale.to(device=q.device, dtype=dtype)
        is_sqrt = bool((sc < 0).any().item())
        if is_sqrt:
            s = q.to(dtype) * (-sc)
            return s * s
        return q.to(dtype) * sc
    if scale == 0.0:
        return torch.zeros(q.shape, dtype=dtype, device=q.device)
    if scale < 0.0:
        s = q.to(dtype) * (-scale)
        return s * s
    return q.to(dtype) * scale


def _unpack_moment(entry: torch.Tensor | tuple, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(entry, tuple) and len(entry) == 2:
        return _dequantize_int8(entry[0], entry[1], dtype)
    return entry


def _move_moment(entry: torch.Tensor | tuple | None, device: torch.device | str) -> torch.Tensor | tuple | None:
    if entry is None:
        return None
    if isinstance(entry, tuple) and len(entry) == 2:
        sc = entry[1].to(device) if isinstance(entry[1], torch.Tensor) else entry[1]
        return (entry[0].to(device), sc)
    return entry.to(device)


def state_names(state: dict) -> list[str]:
    """Names of a tile's Adam moments that exist so far."""
    return [name for name in state["names"] if name in state]


def cpu_state(weights: dict) -> dict:
    """State dict moved to the CPU for writing."""
    return {name: tensor.detach().cpu() for name, tensor in weights.items()}


def cpu_adam(state: dict) -> dict:
    """Adam state moved to the CPU for writing (supports FP32 and INT8 quantized moments)."""
    return {
        **state,
        **{
            name: (_move_moment(m, "cpu"), _move_moment(v, "cpu"))
            for name in state_names(state)
            for m, v in [state[name]]
        },
    }


@torch.no_grad()
def clip_grads(gradients: list[torch.Tensor], max_norm: float) -> list[torch.Tensor]:
    """Scale `gradients` in-place if their combined L2 norm exceeds `max_norm` (>0)."""
    if max_norm <= 0.0 or not gradients:
        return gradients
    tot_sq = sum(float(g.detach().float().pow(2).sum().item()) for g in gradients)
    norm = tot_sq ** 0.5
    if norm > max_norm:
        scale = max_norm / (norm + 1e-8)
        for g in gradients:
            g.mul_(scale)
    return gradients


@torch.no_grad()
def adam_step(parameters: list[torch.Tensor], gradients: list[torch.Tensor], state: dict, lr: float, weight_decay: float,
              betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, quantized: bool = False,
              max_grad_norm: float = 0.0, cautious_diff: bool = False, stale_diff: bool = False,
              global_step: int = 0) -> None:
    """One AdamW step in place, with optional L2 gradient clipping, INT8 sqrt-v moments, cautious diff, and staleness decay."""
    clip_grads(gradients, max_grad_norm)
    beta1, beta2 = betas
    state["step"] += 1
    step = state["step"]
    bias1, bias2 = 1 - beta1 ** step, 1 - beta2 ** step
    eff_lr = lr
    stale_decay = 1.0
    if stale_diff and global_step > 0:
        last_gs = int(state.get("last_global_step", 0))
        if last_gs > 0 and (global_step - last_gs) > 1:
            dt = global_step - last_gs
            stale_decay = beta1 ** min(dt - 1, 32)
            eff_lr = lr * min(1.35, 1.0 + 0.08 * math.log(dt))
    for name, p, g in zip(state["names"], parameters, gradients):
        if name not in state:
            m_prev = torch.zeros_like(p)
            v = torch.zeros_like(p)
        else:
            m_raw, v_raw = state[name]
            m_prev = _unpack_moment(m_raw, p.dtype)
            v = _unpack_moment(v_raw, p.dtype)
        if stale_decay != 1.0:
            m_prev = m_prev * stale_decay
        if cautious_diff:
            m = m_prev.mul(beta1).add(g, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            u = m if step == 1 else (m + 0.2 * (g - m_prev))
            u_hat = u / bias1
            mask = (u_hat * g > 0).to(g.dtype)
            phi = (mask.numel() / (mask.sum() + 1.0)).clamp(1.0, 4.0)
            denom = (v.sqrt() / bias2 ** 0.5).add_(eps)
            p.add_((u_hat * mask * phi) / denom, alpha=-eff_lr)
        else:
            m = m_prev
            m.mul_(beta1).add_(g, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            denom = (v.sqrt() / bias2 ** 0.5).add_(eps)
            p.add_(m / denom, alpha=-eff_lr / bias1)
        p.mul_(1 - eff_lr * weight_decay)
        state[name] = (_quantize_int8(m), _quantize_v_int8(v)) if quantized else (m, v)
    if stale_diff and global_step > 0:
        state["last_global_step"] = int(global_step)


@torch.no_grad()
def newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Jordan / Moonlight) computed on the smaller Gram matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.t()
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


@torch.no_grad()
def muon_step(parameters: list[torch.Tensor], gradients: list[torch.Tensor], state: dict, lr: float, weight_decay: float,
              momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, betas: tuple[float, float] = (0.9, 0.999),
              eps: float = 1e-8, quantized: bool = False, max_grad_norm: float = 0.0,
              muon_lr_scale: float = 1.0) -> None:
    """Hybrid 8-bit paged Muon step: single INT8 momentum buffer + Newton-Schulz + Moonlight RMS scaling on 2D matrices,
    and FP32-scale INT8 AdamW on 1D norms/scalars (no `v` buffer stored for 2D tile matrices)."""
    clip_grads(gradients, max_grad_norm)
    beta1, beta2 = betas
    state["step"] += 1
    step = state["step"]
    bias1, bias2 = 1 - beta1 ** step, 1 - beta2 ** step
    for name, p, g in zip(state["names"], parameters, gradients):
        if p.ndim == 2 and min(p.shape) >= 2:
            if name not in state:
                buf = g.clone()
            else:
                m_raw, _ = state[name]
                buf = _unpack_moment(m_raw, p.dtype).mul(momentum).add_(g, alpha=1.0 - momentum)
            u = g.mul(1.0 - momentum).add(buf, alpha=momentum) if (nesterov and step > 1) else buf
            orth = newton_schulz_5(u, steps=ns_steps, eps=eps)
            rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1))) * muon_lr_scale
            p.mul_(1.0 - lr * weight_decay)
            p.add_(orth, alpha=-lr * rms_scale)
            state[name] = (_quantize_int8(buf) if quantized else buf, None)
        else:
            if name not in state or state[name][1] is None:
                m = torch.zeros_like(p)
                v = torch.zeros_like(p)
            else:
                m_raw, v_raw = state[name]
                m = _unpack_moment(m_raw, p.dtype)
                v = _unpack_moment(v_raw, p.dtype)
            m.mul_(beta1).add_(g, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            denom = (v.sqrt() / bias2 ** 0.5).add_(eps)
            p.add_(m / denom, alpha=-lr / bias1)
            p.mul_(1.0 - lr * weight_decay)
            state[name] = (_quantize_int8(m), _quantize_v_int8(v)) if quantized else (m, v)


def tile_parameters(tile: Tile) -> list[torch.Tensor]:
    """A tile's trainable tensors in a fixed order; Adam state is keyed by the same order."""
    params = [layer.weight for layer in (tile.q, tile.k, tile.v)]
    if tile.o is not None:
        params.append(tile.o.weight)
    params.extend(layer.weight for layer in (tile.w_gate, tile.w_up, tile.w_down))
    params.append(tile.norm.weight)
    if tile.diff_lambda is not None:
        params.append(tile.diff_lambda)
    if tile.vel_gain is not None:
        params.append(tile.vel_gain)
    return params


def fresh_state(attn_out_proj: bool = False, diff_attn: bool = False, wave_velocity: bool = False) -> dict:
    """An Adam state with no moments yet; moments are created lazily at the first step for a tensor."""
    names = ["q", "k", "v"]
    if attn_out_proj:
        names.append("o")
    names.extend(["w_gate", "w_up", "w_down", "norm"])
    if diff_attn:
        names.append("diff_lambda")
    if wave_velocity:
        names.append("vel_gain")
    return {"step": 0, "names": names}


def quantize_tile_weights(weights: dict[str, torch.Tensor], bits: int = 8) -> dict:
    """Quantize 2D tile weight matrices to FP32-scaled INT8 or group-64 packed INT4 for compact disk slabs."""
    if bits not in (4, 8):
        return weights
    out: dict = {}
    for k, t in weights.items():
        if isinstance(t, torch.Tensor) and t.ndim == 2 and t.numel() >= 64:
            t_f = t.detach().float()
            if bits == 4:
                rows, cols = t_f.shape
                pad = (-cols) % 64
                if pad:
                    t_f = F.pad(t_f, (0, pad))
                groups = t_f.reshape(-1, 64)
                s = (groups.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-30).to(torch.float32)
                q_u4 = (torch.clamp(torch.round(groups / s), -7, 7).to(torch.int16) + 8).to(torch.uint8)
                q_pairs = q_u4.reshape(-1, 32, 2)
                packed = (q_pairs[..., 0] << 4) | q_pairs[..., 1]
                out[k] = {"__q4__": True, "q": packed.cpu(), "s": s.squeeze(-1).cpu(), "shape": (rows, cols)}
            else:
                s = (t_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30).to(torch.float32)
                q = torch.clamp(torch.round(t_f / s), -127, 127).to(torch.int8)
                out[k] = {"__q8__": True, "q": q.cpu(), "s": s.cpu()}
        else:
            out[k] = t.detach().cpu() if isinstance(t, torch.Tensor) else t
    return out


def dequantize_tile_weights(weights: dict) -> dict[str, torch.Tensor]:
    """Transparently dequantize INT8 or group-64 packed INT4 tile weight entries back to float32."""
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


class PageStore:
    """One file per tile under `root`; a missing file means the tile has never been saved."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.reads = self.writes = 0

    def path(self, index: int) -> Path:
        return self.root / f"tile-{index:02d}.pt"

    def has(self, index: int) -> bool:
        return self.path(index).exists()

    def load(self, index: int, device: torch.device | None = None) -> dict:
        self.reads += 1
        return torch.load(self.path(index), map_location=device or "cpu", weights_only=True)

    def save(self, index: int, record: dict) -> None:
        self.writes += 1
        self.root.mkdir(parents=True, exist_ok=True)
        torch.save(record, self.path(index))

    def flush(self) -> None:
        """No-op for direct disk store; overridden by L2PageStore."""

    def prefetch(self, indices: list[int]) -> None:
        """No-op for direct disk store; overridden by L2PageStore."""


class L2PageStore(PageStore):
    """Arm P4 Rev 2: Unpinned Host-RAM L2 LRU cache wrapping a backing PageStore or PackedSlabStore.
    Absorbs Phase-A/Phase-B evictions in CPU RAM and flushes dirty tiles to SSD only on L2 eviction or flush()."""

    def __init__(self, root: Path, l2_capacity: int = 32, backing: PageStore | None = None) -> None:
        super().__init__(root)
        self.l2_capacity = l2_capacity
        self.backing = backing or PageStore(root)
        self.cache: dict[int, dict] = {}
        self.dirty: set[int] = set()
        self.l2_hits = 0

    def has(self, index: int) -> bool:
        return index in self.cache or self.backing.has(index)

    def load(self, index: int, device: torch.device | None = None) -> dict:
        if index in self.cache:
            self.l2_hits += 1
            rec = self.cache[index] = self.cache.pop(index)
            dev = device or torch.device("cpu")
            return {
                "weights": {
                    k: (
                        {"__q8__": True, "q": v["q"].to(dev), "s": v["s"].to(dev)}
                        if isinstance(v, dict) and v.get("__q8__")
                        else (
                            {"__q4__": True, "q": v["q"].to(dev), "s": v["s"].to(dev), "shape": v["shape"]}
                            if isinstance(v, dict) and v.get("__q4__")
                            else v.to(dev)
                        )
                    )
                    for k, v in rec["weights"].items()
                },
                "adam": {
                    **rec["adam"],
                    **{n: (_move_moment(m, dev), _move_moment(v, dev)) for n in state_names(rec["adam"]) for m, v in [rec["adam"][n]]},
                },
                "seed": rec["seed"],
            }
        rec = self.backing.load(index, device)
        self.reads = self.backing.reads
        return rec

    def save(self, index: int, record: dict) -> None:
        if index not in self.cache and len(self.cache) >= self.l2_capacity:
            old_idx = next(iter(self.cache))
            old_rec = self.cache.pop(old_idx)
            if old_idx in self.dirty:
                self.backing.save(old_idx, old_rec)
                self.writes = self.backing.writes
                self.dirty.discard(old_idx)
        self.cache[index] = record
        self.cache[index] = self.cache.pop(index)
        self.dirty.add(index)

    def flush(self) -> None:
        for idx in list(self.dirty):
            if idx in self.cache:
                self.backing.save(idx, self.cache[idx])
        self.dirty.clear()
        self.backing.flush()
        self.writes = self.backing.writes

    def prefetch(self, indices: list[int]) -> None:
        """Warm uncached tile indices into L2 RAM without evicting dirty entries once full."""
        for idx in indices:
            if idx in self.cache or len(self.cache) >= self.l2_capacity:
                continue
            if self.backing.has(idx):
                self.cache[idx] = self.backing.load(idx, torch.device("cpu"))
                self.reads = self.backing.reads


class PackedSlabStore(PageStore):
    """Slot-reusing contiguous binary slab store (`tiles.slab` + `tiles.idx.json`) for sequential NVMe reads."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.slab_path = root / "tiles.slab"
        self.idx_path = root / "tiles.idx.json"
        self.index: dict[str, list[int]] = json.loads(self.idx_path.read_text(encoding="utf-8")) if self.idx_path.exists() else {}

    def has(self, index: int) -> bool:
        return str(index) in self.index or super().has(index)

    def load(self, index: int, device: torch.device | None = None) -> dict:
        key = str(index)
        if key not in self.index:
            return super().load(index, device)
        self.reads += 1
        entry = self.index[key]
        offset, length = entry[0], entry[1]
        with open(self.slab_path, "rb") as fh:
            fh.seek(offset)
            buf = io.BytesIO(fh.read(length))
        return torch.load(buf, map_location=device or "cpu", weights_only=True)

    def save(self, index: int, record: dict) -> None:
        self.writes += 1
        self.root.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        torch.save(record, buf)
        raw = buf.getvalue()
        key = str(index)
        if key in self.index and self.slab_path.exists():
            entry = self.index[key]
            offset, cap = entry[0], (entry[2] if len(entry) > 2 else entry[1])
            if len(raw) <= cap:
                with open(self.slab_path, "r+b") as fh:
                    fh.seek(offset)
                    fh.write(raw)
                self.index[key] = [offset, len(raw), cap]
                return
        cap = ((len(raw) + (len(raw) >> 3) + 4095) // 4096) * 4096
        with open(self.slab_path, "ab") as fh:
            offset = fh.tell()
            fh.write(raw)
            if cap > len(raw):
                fh.write(b"\x00" * (cap - len(raw)))
        self.index[key] = [offset, len(raw), cap]

    def compact(self) -> None:
        """Defragment `tiles.slab` in-place so dead superseded slots are reclaimed."""
        if not self.index or not self.slab_path.exists():
            return
        tmp = self.root / "tiles.slab.tmp"
        new_idx: dict[str, list[int]] = {}
        with open(self.slab_path, "rb") as src, open(tmp, "wb") as dst:
            for key in sorted(self.index, key=int):
                off, length = self.index[key][0], self.index[key][1]
                src.seek(off)
                raw = src.read(length)
                cap = ((length + (length >> 3) + 4095) // 4096) * 4096
                n_off = dst.tell()
                dst.write(raw)
                if cap > length:
                    dst.write(b"\x00" * (cap - length))
                new_idx[key] = [n_off, length, cap]
        tmp.replace(self.slab_path)
        self.index = new_idx
        self.flush()

    def flush(self) -> None:
        if self.index:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / "tiles.idx.json.tmp"
            tmp.write_text(json.dumps(self.index), encoding="utf-8")
            os.replace(tmp, self.idx_path)


class ResidentCache:
    """Holds at most `capacity` tiles; a page-in evicts the least recently used tile, writing it back if it changed."""

    def __init__(self, cfg: TilesConfig, store: PageStore | None, capacity: int) -> None:
        self.cfg, self.store, self.capacity = cfg, store, capacity
        self.slab_bits = int(getattr(cfg, "slab_bits", 0))
        self.tiles: dict[int, Tile] = {}
        self.adam: dict[int, dict] = {}
        self.dirty: set[int] = set()
        self.peak_resident = 0
        self.device = torch.device("cpu")

    def resident_bytes(self) -> int:
        """Bytes of tile tensors in memory (handles FP32, INT8 quantized moments, and Muon single-buffer state)."""
        moments = 0
        for state in self.adam.values():
            for name in state_names(state):
                for entry in state[name]:
                    if entry is None:
                        continue
                    t = entry[0] if isinstance(entry, tuple) else entry
                    moments += t.numel() * t.element_size()
        return sum(p.numel() * p.element_size() for tile in self.tiles.values() for p in tile_parameters(tile)) + moments

    def get(self, index: int) -> Tile:
        """Returns the tile, paging it in from the store (or initialising it) when it is not resident."""
        if index not in self.tiles:
            if len(self.tiles) >= self.capacity:
                self.evict(next(iter(self.tiles)))  # dict order is least recently used first
            tile = Tile(self.cfg, seed=1000 + index, tile_index=index)
            if self.store and self.store.has(index):
                record = self.store.load(index, self.device)
                tile.load_state_dict(dequantize_tile_weights(record["weights"]))
                self.adam[index] = record["adam"]
            else:
                self.adam[index] = fresh_state(self.cfg.attn_out_proj, self.cfg.diff_attn, self.cfg.wave_velocity)
            tile.to(self.device)
            self.adam[index] = {
                **self.adam[index],
                **{
                    name: (_move_moment(m, self.device), _move_moment(v, self.device))
                    for name in state_names(self.adam[index])
                    for m, v in [self.adam[index][name]]
                },
            }
            self.tiles[index] = tile
            self.peak_resident = max(self.peak_resident, len(self.tiles))
        self.tiles[index] = self.tiles.pop(index)  # move to most recently used
        return self.tiles[index]

    def evict(self, index: int) -> None:
        """Writes a changed tile back (quantizing weights when `slab_bits` is 4 or 8), then forgets it."""
        if index in self.dirty and self.store:
            tile = self.tiles[index]
            w_out = cpu_state(tile.state_dict())
            if self.slab_bits in (4, 8):
                w_out = quantize_tile_weights(w_out, bits=self.slab_bits)
            self.store.save(index, {"weights": w_out, "adam": cpu_adam(self.adam[index]), "seed": tile.seed})
        self.dirty.discard(index)
        self.adam.pop(index)
        del self.tiles[index]

    def mark_dirty(self, index: int) -> None:
        self.dirty.add(index)
