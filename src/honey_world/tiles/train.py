"""Scale-ladder trainer for the tiled core: the model grows by adding tiles; the resident set stays at `resident` tiles."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..text_data import ByteCorpus, decode
from . import step as S
from .delta_pheromone import DeltaPheromoneConfig
from .model import TilesConfig
from .pheromone import PheromoneConfig

WINDOW = 256


def parameters(cfg: TilesConfig) -> int:
    """Trainable parameters: core (embedding, router, norm, optional write/delta heads) plus every tile."""
    d = cfg.d_model
    base = cfg.vocab_size * d + d * cfg.n_tiles + d + cfg.n_tiles * (3 * d * d + 3 * d * d * cfg.ffn_mult + d)
    dw = (d * d + d + 1) if cfg.diff_write else 0
    dp = (4 * d * cfg.delta_rank + d + 1) if cfg.delta_rank > 0 else 0
    return base + dw + dp


def dev_bits(model: S.TiledModel, corpus: ByteCorpus, device: torch.device, windows: int = 32) -> float:
    """Held-out bits per byte on fixed dev windows, with no update (stashes/zeros pheromones for clean strided eval)."""
    saved = None
    if model.pheromone is not None:
        saved = (model.pheromone.batch_size, model.pheromone.field.clone(), model.pheromone.neg_field.clone())
    saved_d = None
    if model.delta_pheromone is not None:
        saved_d = (
            model.delta_pheromone.batch_size,
            model.delta_pheromone.S.detach().clone(),
            model.delta_pheromone.regions.detach().clone(),
            model.delta_pheromone.active_flower.detach().clone(),
        )
    try:
        total, count = 0.0, 0
        for x in torch.chunk(corpus.dev_windows(windows).to(device), 8):
            if model.pheromone is not None:
                model.pheromone.reset(x.size(0))
            if model.delta_pheromone is not None:
                model.delta_pheromone.reset(x.size(0))
            logits = S.predict(model, x)
            total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
            count += x[:, 1:].numel()
        return total / count / math.log(2)
    finally:
        if saved is not None and model.pheromone is not None:
            bs, f_pos, f_neg = saved
            model.pheromone.reset(bs)
            model.pheromone.field.copy_(f_pos)
            model.pheromone.neg_field.copy_(f_neg)
        if saved_d is not None and model.delta_pheromone is not None:
            bs_d, s_old, reg_old, af_old = saved_d
            model.delta_pheromone.reset(bs_d)
            model.delta_pheromone.S.copy_(s_old)
            model.delta_pheromone.regions.copy_(reg_old)
            model.delta_pheromone.active_flower.copy_(af_old)


def train(cfg: TilesConfig, corpus_path: str, steps: int, batch: int, resident: int, lr: float, seed: int, device: torch.device,
          root: Path, eval_every: int = 250, sample_bytes: int = 160, pheromone_cfg: PheromoneConfig | None = None,
          sequential: bool = False, jepa_weight: float = 0.0, detach_write: bool = False, l2_tiles: int = 0,
          resume: bool = False, delta_cfg: DeltaPheromoneConfig | None = None, delta_contrastive: float = 0.0) -> dict:
    """Runs `steps` next-byte steps on random or sequential windows; returns held-out loss over time and paging counts."""
    streams = batch if sequential else 1
    if resume and (root / "core.pt").exists():
        model = S.load(root, capacity=resident, l2_tiles=l2_tiles)
        model.lr = lr
        model.jepa_weight = jepa_weight
        model.detach_write = detach_write
        model.delta_contrastive = delta_contrastive
        for name in list(model.core_adam.get("names", [])):
            if name in model.core_adam:
                m_t, v_t = model.core_adam[name]
                model.core_adam[name] = (m_t.to(device), v_t.to(device))
    else:
        model = S.build(cfg, root, resident, seed, pheromone_cfg=pheromone_cfg, jepa_weight=jepa_weight,
                        pheromone_streams=streams, detach_write=detach_write, l2_tiles=l2_tiles,
                        delta_cfg=delta_cfg, delta_contrastive=delta_contrastive)
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)
    corpus = ByteCorpus.from_path(corpus_path, WINDOW, 0.02)
    rng = np.random.default_rng(seed)
    stride = max(1, (corpus.dev_start - WINDOW) // max(batch, 1))
    offsets = np.arange(batch, dtype=np.int64) * stride
    curve, started = [], time.monotonic()
    step_seconds = []
    for index in range(1, steps + 1):
        tick = time.monotonic()
        if sequential:
            rows = [corpus.data[o : o + WINDOW] for o in offsets]
            batch_tokens = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            offsets = (offsets + WINDOW) % (corpus.dev_start - WINDOW)
        else:
            batch_tokens = torch.from_numpy(np.asarray(corpus.sample_batch(rng, batch))).to(device)
        model.step(batch_tokens)
        step_seconds.append(time.monotonic() - tick)
        if index % eval_every == 0 or index == steps:
            model.save(root)  # periodic checkpoint, so a wall-limited run keeps its state
            curve.append({"step": index, "dev_bpb": round(dev_bits(model, corpus, device), 4), "seconds": round(time.monotonic() - started, 1),
                        "mean_step_seconds": round(float(np.mean(step_seconds[-eval_every:])), 2)})
            print(f"step {index}/{steps} dev_bpb={curve[-1]['dev_bpb']:.4f} elapsed={curve[-1]['seconds']}s", flush=True)
    model.save(root)
    return {"curve": curve, "parameters": parameters(cfg), "peak_resident_tiles": model.cache.peak_resident,
            "resident_bytes_before_save": model.cache.resident_bytes(), "pages_read": model.cache.store.reads if model.cache.store else 0,
            "pages_written": model.cache.store.writes if model.cache.store else 0,
            "mean_step_seconds": round(float(np.mean(step_seconds)), 3),
            "sample": decode(S.greedy(model, list(b"Once upon a time"), sample_bytes)) if sample_bytes > 0 else None}


def main() -> None:
    """Entry point: python -m honey_world.tiles.train --corpus PATH --steps N --tiles K --resident R --out NAME"""
    p = argparse.ArgumentParser(description="Tiled-core scale ladder.")
    p.add_argument("--corpus", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="tiles-smoke")
    p.add_argument("--tiles", type=int, default=5)
    p.add_argument("--resident", type=int, default=2)
    p.add_argument("--visits", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--sample-bytes", type=int, default=160)  # 0 skips the sample; each generated byte pages every tile
    p.add_argument("--pheromone", action="store_true", help="Enable ant-colony stigmergic pheromone context.")
    p.add_argument("--pheromone-decay", type=float, default=0.10)
    p.add_argument("--pheromone-deposit", type=float, default=0.25)
    p.add_argument("--pheromone-bias", type=float, default=0.50)
    p.add_argument("--sequential", action="store_true", help="Advance batch streams sequentially by WINDOW bytes per step.")
    p.add_argument("--jepa-weight", type=float, default=0.0, help="Weight of StepJEPA pheromone-to-next-window latent loss.")
    p.add_argument("--heads", type=int, default=1, help="Number of attention heads per tile.")
    p.add_argument("--alibi", action="store_true", help="Enable parameter-free ALiBi linear positional distance bias (Press et al., 2022).")
    p.add_argument("--waves", type=int, default=1, help="Number of sequential disjoint tile-streaming waves (Arm P1).")
    p.add_argument("--pre-norm", action="store_true", help="Apply parameter-free pre-attention/router RMSNorm.")
    p.add_argument("--residual-scale", type=float, default=None, help="Per-wave residual multiplier (defaults to 1/waves).")
    p.add_argument("--diff-write", action="store_true", help="Enable Arm P3 1-step differentiable cross-window pheromone write gate.")
    p.add_argument("--detach-write", action="store_true", help="Control C3: keep write_proj/write_gate params but detach cross-window grad.")
    p.add_argument("--chunk-size", type=int, default=0, help="Arm P4: causal lookback chunk size for routing (0=per-byte).")
    p.add_argument("--max-active-tiles", type=int, default=0, help="Arm P4: batch-level active tile cap per wave (0=uncapped).")
    p.add_argument("--l2-tiles", type=int, default=0, help="Arm P4: Host-RAM L2 LRU tile cache capacity (0=disk only).")
    p.add_argument("--resume", action="store_true", help="Resume/continue training from existing `work/runs/<out>/pages/core.pt`.")
    p.add_argument("--delta-rank", type=int, default=0, help="Arm P2: Delta-Rule fast-weight matrix pheromone rank (e.g. 32).")
    p.add_argument("--delta-decay", type=float, default=0.05)
    p.add_argument("--delta-alpha", type=float, default=0.20)
    p.add_argument("--delta-contrastive", type=float, default=0.0, help="Shuffled-stream contrastive margin weight for Delta-Rule S.")
    p.add_argument("--sparse-write-topk", type=int, default=0, help="Stage 1 B1 fix: write only top-k highest-salience tokens per stream/window.")
    p.add_argument("--flower-regions", type=int, default=1, help="Stage 1 D1 fix: isolated DeltaPheromoneField regions per flower family.")
    p.add_argument("--diff-route", action="store_true", help="Enable differentiable unbiased Top-K tile affinity gating.")
    p.add_argument("--aux-free-balance", action="store_true", help="Enable DeepSeek-V3 auxiliary-loss-free dynamic router_bias balancing.")
    p.add_argument("--bias-lr", type=float, default=1e-3, help="Out-of-autograd step size for dynamic router_bias load balancing.")
    p.add_argument("--delta-householder", action="store_true", help="Enable sequential contractive Householder fast-weight updates.")
    p.add_argument("--surprise-momentum", type=float, default=0.0, help="Titans causal exponential momentum on token surprise before top-k.")
    p.add_argument("--reset-on-doc-end", action="store_true", help="Reset stream fast-weight matrix S[b] across DOC_END (0x03) boundaries.")
    args = p.parse_args()
    res_scale = args.residual_scale if args.residual_scale is not None else (1.0 / max(args.waves, 1))
    use_pre_norm = args.pre_norm or (args.waves > 1)
    bank = args.tiles // args.waves
    cfg = TilesConfig(
        n_tiles=args.tiles, visits=min(args.visits, bank), n_heads=args.heads, alibi=args.alibi,
        waves=args.waves, pre_norm=use_pre_norm, residual_scale=res_scale, diff_write=args.diff_write,
        chunk_size=args.chunk_size, max_active_tiles=args.max_active_tiles, delta_rank=args.delta_rank,
        diff_route=args.diff_route, aux_free_balance=args.aux_free_balance, bias_lr=args.bias_lr,
    )
    p_cfg = PheromoneConfig(args.pheromone_decay, args.pheromone_deposit, args.pheromone_bias) if args.pheromone else None
    d_cfg = (DeltaPheromoneConfig(
        args.delta_rank, args.delta_decay, args.delta_alpha,
        sparse_topk=args.sparse_write_topk, flower_regions=args.flower_regions,
        householder=args.delta_householder, surprise_momentum=args.surprise_momentum,
        reset_on_doc_end=args.reset_on_doc_end,
    ) if args.delta_rank > 0 else None)
    root = Path("work/runs") / args.out
    report = train(cfg, args.corpus, args.steps, args.batch, args.resident, args.lr, args.seed, torch.device(args.device), root / "pages", args.eval_every,
                   args.sample_bytes, pheromone_cfg=p_cfg, sequential=args.sequential, jepa_weight=args.jepa_weight,
                   detach_write=args.detach_write, l2_tiles=args.l2_tiles, resume=args.resume, delta_cfg=d_cfg,
                   delta_contrastive=args.delta_contrastive)
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps({"config": vars(cfg), "resident": args.resident, "steps": args.steps, "batch": args.batch,
                                                  "device": args.device, "sequential": args.sequential, "jepa_weight": args.jepa_weight,
                                                  "pheromone": vars(p_cfg) if p_cfg else None,
                                                  "delta_pheromone": vars(d_cfg) if d_cfg else None, **report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
