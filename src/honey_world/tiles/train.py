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
from .model import TilesConfig

WINDOW = 256


def parameters(cfg: TilesConfig) -> int:
    """Trainable parameters: core (embedding, router, norm) plus every tile."""
    d = cfg.d_model
    return cfg.vocab_size * d + d * cfg.n_tiles + d + cfg.n_tiles * (3 * d * d + 3 * d * d * cfg.ffn_mult)


def dev_bits(model: S.TiledModel, corpus: ByteCorpus, device: torch.device, windows: int = 32) -> float:
    """Held-out bits per byte on fixed dev windows, with no update."""
    total, count = 0.0, 0
    for x in torch.chunk(corpus.dev_windows(windows).to(device), 8):
        logits = S.predict(model, x)
        total += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
    return total / count / math.log(2)


def train(cfg: TilesConfig, corpus_path: str, steps: int, batch: int, resident: int, lr: float, seed: int, device: torch.device,
          root: Path, eval_every: int = 250) -> dict:
    """Runs `steps` next-byte steps on random windows; returns held-out loss over time and paging counts."""
    model = S.build(cfg, root, resident, seed)
    model.core.to(device)
    model.cache.device = device
    corpus = ByteCorpus.from_path(corpus_path, WINDOW, 0.02)
    rng = np.random.default_rng(seed)
    curve, started = [], time.monotonic()
    for index in range(1, steps + 1):
        model.step(torch.from_numpy(np.asarray(corpus.sample_batch(rng, batch))).to(device))
        if index % eval_every == 0 or index == steps:
            curve.append({"step": index, "dev_bpb": round(dev_bits(model, corpus, device), 4), "seconds": round(time.monotonic() - started, 1)})
            print(f"step {index}/{steps} dev_bpb={curve[-1]['dev_bpb']:.4f} elapsed={curve[-1]['seconds']}s", flush=True)
    model.save(root)
    return {"curve": curve, "parameters": parameters(cfg), "peak_resident_tiles": model.cache.peak_resident,
            "resident_bytes_before_save": model.cache.resident_bytes(), "pages_read": model.cache.store.reads if model.cache.store else 0,
            "pages_written": model.cache.store.writes if model.cache.store else 0,
            "sample": decode(S.greedy(model, list(b"Once upon a time"), 160))}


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
    args = p.parse_args()
    cfg = TilesConfig(n_tiles=args.tiles, visits=min(args.visits, args.tiles))
    root = Path("work/runs") / args.out
    report = train(cfg, args.corpus, args.steps, args.batch, args.resident, args.lr, args.seed, torch.device(args.device), root / "pages")
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps({"config": vars(cfg), "resident": args.resident, "steps": args.steps, "batch": args.batch,
                                                  "device": args.device, **report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
