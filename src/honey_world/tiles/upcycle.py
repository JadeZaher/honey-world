"""Tiled-MoE Upcycling: mount pure-FFN paged Honey-World Specialist Tile Packs onto a frozen pretrained code trunk.

Preserves Day-1 coding quality (zero-initialized `w_down` -> bit-exact trunk identity at step 0),
reuses Honey-World's `PackedSlabStore` + `L2PageStore` + per-row INT8 `sqrt(v)` paged Adam (`pager.py`),
and supports multi-pack co-mounting with zero base-model catastrophic forgetting.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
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
    created_at: str = ""


class FFNTile(nn.Module):
    """Pure SwiGLU FFN specialist tile (no Q/K/V, so trunk GQA KV-cache stays O(1) per decoded token)."""

    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        super().__init__()
        self.seed = seed
        self.norm = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        torch.manual_seed(seed)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.zeros_(self.w_down.weight)  # Day-0 exact identity with frozen pretrained trunk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


def ffn_tile_params(tile: FFNTile) -> list[torch.Tensor]:
    return [tile.w_gate.weight, tile.w_up.weight, tile.w_down.weight, tile.norm.weight]


def fresh_ffn_adam() -> dict:
    return {"step": 0, "names": ["w_gate", "w_up", "w_down", "norm"]}


class FFNTileCache:
    """Bounded LRU resident cache of `FFNTile`s backed by `L2PageStore`-over-`PackedSlabStore`."""

    def __init__(self, d_model: int, d_ff: int, store: L2PageStore, capacity: int, device: torch.device) -> None:
        self.d_model, self.d_ff, self.store, self.capacity, self.device = d_model, d_ff, store, capacity, device
        self.tiles: dict[int, FFNTile] = {}
        self.adam: dict[int, dict] = {}
        self.dirty: set[int] = set()
        self.peak_resident = 0

    def get(self, index: int) -> FFNTile:
        if index not in self.tiles:
            if len(self.tiles) >= self.capacity:
                self.evict(next(iter(self.tiles)))
            tile = FFNTile(self.d_model, self.d_ff, seed=20000 + index)
            if self.store.has(index):
                rec = self.store.load(index, self.device)
                tile.load_state_dict(rec["weights"])
                self.adam[index] = rec["adam"]
            else:
                self.adam[index] = fresh_ffn_adam()
            tile.to(self.device)
            self.tiles[index] = tile
            self.peak_resident = max(self.peak_resident, len(self.tiles))
        self.tiles[index] = self.tiles.pop(index)
        return self.tiles[index]

    def evict(self, index: int) -> None:
        if index in self.dirty:
            t = self.tiles[index]
            self.store.save(index, {"weights": cpu_state(t.state_dict()), "adam": cpu_adam(self.adam[index]), "seed": t.seed})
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
                 resident_tiles: int = 8, l2_tiles: int = 16) -> None:
        self.pack_dir, self.cfg, self.device = pack_dir, cfg, device
        backing = PackedSlabStore(pack_dir)
        store = L2PageStore(pack_dir, l2_capacity=l2_tiles, backing=backing)
        self.cache = FFNTileCache(cfg.d_model, cfg.d_ff, store, capacity=resident_tiles, device=device)
        self.routers = nn.ModuleDict({str(l): nn.Linear(cfg.d_model, cfg.tiles_per_layer, bias=False) for l in cfg.hook_layers}).to(device)
        self.router_adam = {str(l): {"step": 0, "names": ["w"]} for l in cfg.hook_layers}
        r_path = pack_dir / "routers.pt"
        if r_path.exists():
            rec = torch.load(r_path, map_location=device, weights_only=True)
            self.routers.load_state_dict(rec["routers"], strict=False)
            if "adam" in rec:
                self.router_adam = rec["adam"]
        else:
            for r in self.routers.values():
                nn.init.normal_(r.weight, std=0.02)

    def tile_id(self, layer_idx: int, local_k: int) -> int:
        pos = self.cfg.hook_layers.index(layer_idx)
        return pos * self.cfg.tiles_per_layer + local_k

    def forward_layer(self, layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        """Compute additive specialist FFN delta for `hidden` [B, T, D] at `layer_idx`."""
        router = self.routers[str(layer_idx)]
        logits = router(hidden)  # [B, T, K]
        k = min(self.cfg.top_k, self.cfg.tiles_per_layer)
        vals, idx = logits.topk(k, dim=-1)
        gates = F.softmax(vals, dim=-1)  # [B, T, k]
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
        return delta.view_as(hidden)

    def save(self) -> None:
        self.pack_dir.mkdir(parents=True, exist_ok=True)
        self.cache.flush()
        (self.pack_dir / "manifest.json").write_text(json.dumps(vars(self.cfg), indent=2), encoding="utf-8")
        torch.save({
            "routers": {k: v.detach().cpu() for k, v in self.routers.state_dict().items()},
            "adam": {l: cpu_adam(st) for l, st in self.router_adam.items()},
        }, self.pack_dir / "routers.pt")


def _get_transformer_layers(trunk: nn.Module) -> nn.ModuleList:
    if hasattr(trunk, "model") and hasattr(trunk.model, "layers"):
        return trunk.model.layers
    if hasattr(trunk, "transformer") and hasattr(trunk.transformer, "h"):
        return trunk.transformer.h
    if hasattr(trunk, "layers"):
        return trunk.layers
    raise ValueError("Unsupported trunk architecture: expected `.model.layers`, `.transformer.h`, or `.layers`")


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
        raw["hook_layers"] = tuple(raw["hook_layers"])
        cfg = UpcyclePackConfig(**{k: raw[k] for k in UpcyclePackConfig.__dataclass_fields__})
        pack = MountedFFNPack(pack_dir, cfg, self.device, resident_tiles=resident_tiles, l2_tiles=l2_tiles)
        self.packs.append(pack)
        self._rebind_hooks()
        return pack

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

    def train_step(self, input_ids: torch.Tensor, lr: float = 5e-4, weight_decay: float = 0.01,
                   quantized_adam: bool = True, grad_clip: float = 1.0) -> dict:
        """One bounded-memory continual step updating ONLY mounted specialist FFN tiles + routers (trunk frozen)."""
        if not self.packs:
            raise RuntimeError("Mount at least one specialist pack before calling train_step().")
        input_ids = input_ids.to(self.device)
        out = self.trunk(input_ids=input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1))

        # Collect active specialist parameters that participated in the forward pass
        active_tiles: list[tuple[MountedFFNPack, int, FFNTile]] = []
        active_routers: list[tuple[MountedFFNPack, str, nn.Parameter]] = []
        params: list[torch.Tensor] = []
        for pack in self.packs:
            for tid, tile in list(pack.cache.tiles.items()):
                active_tiles.append((pack, tid, tile))
                params.extend(ffn_tile_params(tile))
        for pack in self.packs:
            for l_key, r_mod in pack.routers.items():
                active_routers.append((pack, l_key, r_mod.weight))
                params.append(r_mod.weight)

        grads = torch.autograd.grad(loss, params, allow_unused=True)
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
        for pack, l_key, rw in active_routers:
            rg = grads[cur]
            cur += 1
            if rg is not None:
                adam_step([rw], [rg], pack.router_adam[l_key], lr, weight_decay, quantized=quantized_adam, max_grad_norm=grad_clip)
        return {"loss": float(loss.detach()), "updated_tiles": updated_tiles,
                "peak_resident": max(p.cache.peak_resident for p in self.packs)}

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
                      hook_layers: tuple[int, ...], tiles_per_layer: int = 4, top_k: int = 2) -> UpcyclePackConfig:
    pack_dir.mkdir(parents=True, exist_ok=True)
    cfg = UpcyclePackConfig(
        name=name, base_model=base_model, d_model=d_model, d_ff=d_ff,
        hook_layers=hook_layers, tiles_per_layer=tiles_per_layer, top_k=top_k,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (pack_dir / "manifest.json").write_text(json.dumps(vars(cfg), indent=2), encoding="utf-8")
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description="Tiled-MoE Upcycling CLI (frozen open coder trunk + paged FFN specialist packs).")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--prompt", default="def binary_search(arr, target):\n")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hw = detect_hardware(preferred_device=args.device)
    dev = torch.device(hw.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    trunk = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    coder = UpcycledTiledCoder(trunk, tokenizer=tok, device=dev)
    if not (args.pack / "manifest.json").exists():
        n_layers = len(coder.layers)
        hooks = tuple(range(max(0, n_layers - 4), n_layers))
        init_upcycle_pack(args.pack, args.pack.name, args.model, trunk.config.hidden_size,
                          min(1024, trunk.config.intermediate_size // 4), hooks)
    coder.mount_pack(args.pack)
    t0 = time.monotonic()
    text = coder.generate_code(args.prompt, max_new_tokens=args.max_new)
    print(f"[{hw.device} | {time.monotonic() - t0:.2f}s | model={args.model} | pack={args.pack.name}]")
    print(args.prompt + text)


if __name__ == "__main__":
    main()
