"""Byte-text trainer: next-byte LM loss plus the text StepJEPA latent-chunk loss (findings/WORLD-TEXT-SPEC.md)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import cue_gap
from .config import RunConfig
from .model import StepJEPAModel
from .text_data import ByteCorpus
from .text_eval import dev_bits_per_byte, score_items
from .text_infer import record_inference


def text_losses(model: StepJEPAModel, x: torch.Tensor, chunk: int, steps: int, jepa: bool, shuffle: bool = False) -> dict:
    """LM and text-JEPA losses for a [B, W] byte window.

    LM: mean next-byte cross-entropy over all W-1 positions (tied head), identical in both arms.
    JEPA (only if `jepa`): the window is split into a context x[:, :P], P = W - steps*chunk, and `steps`
    consecutive K-byte chunks c_1..c_T. rollout(context) yields latents z_1..z_T; z_k is regressed (cosine,
    plus a VICReg-style batch-std floor) onto the stop-gradient EMA-encoder state of chunk c_k read alone
    (its last-byte hidden). With `shuffle`, targets are permuted across the batch (matched control).
    """
    h = model.backbone.forward_embeddings(model.backbone.tok_emb(x))
    lm = model._masked_ce(h[:, :-1], x[:, 1:], torch.ones_like(x[:, 1:], dtype=torch.bool))
    if not jepa:
        return {"lm": lm, "jepa": torch.zeros((), device=x.device)}
    context_len = x.size(1) - steps * chunk
    lengths = torch.full((x.size(0),), context_len, device=x.device)
    out = model.rollout(x[:, :context_len], lengths, max_steps=steps)
    chunks = [x[:, context_len + k * chunk : context_len + (k + 1) * chunk] for k in range(steps)]
    chunk_lengths = [torch.full((x.size(0),), chunk, device=x.device)] * steps
    return {"lm": lm, "jepa": model.jepa_transition_loss(out["latents"], chunks, chunk_lengths, shuffle_control=shuffle)}


def run_text(cfg: RunConfig, out_dir: Path | None = None, probe_dir: Path = Path("work/probes")) -> dict:
    """Train one text run, then dev bpb, the cue-gap probe and the inference record; write report.json."""
    t0, tr, tx = time.time(), cfg.train, cfg.text
    if not cfg.model.lm_head or cfg.model.max_seq_len < tx.window:
        raise ValueError("text runs need model.lm_head=true and max_seq_len >= text.window")
    torch.manual_seed(tr.seed)
    device = torch.device(tr.device if tr.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    corpus = ByteCorpus.from_path(tx.path, tx.window, tx.dev_fraction)
    model = StepJEPAModel(cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.lr, weight_decay=tr.weight_decay)
    rng = np.random.default_rng(tr.seed)
    jepa = tr.jepa_weight > 0.0
    curve, last = [], {"lm": 0.0, "jepa": 0.0}
    model.train()
    for step in range(1, tr.steps + 1):
        x = corpus.sample_batch(rng, tr.batch_size).to(device)
        losses = text_losses(model, x, tx.chunk, tx.rollout_steps, jepa, tr.shuffle_control)
        loss = tr.lm_weight * losses["lm"] + tr.jepa_weight * losses["jepa"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if jepa:
            model.update_ema()
        last = {k: v.item() for k, v in losses.items()}
        if step == 1 or step % max(1, tr.steps // 8) == 0 or step == tr.steps:
            bpb = dev_bits_per_byte(model, corpus, 32, device)
            curve.append({"step": step, "lm_bits": last["lm"] / math.log(2), "jepa": last["jepa"], "dev_bpb_32w": bpb})
            print(f"step={step:5d}/{tr.steps} | lm={last['lm']:.4f} ({last['lm']/math.log(2):.3f} bits) | jepa={last['jepa']:.4f} | dev_bpb={bpb:.4f}", flush=True)
    dev_bpb = dev_bits_per_byte(model, corpus, tx.dev_windows, device)
    items = score_items(model, cue_gap.generate(pairs=tx.probe_pairs), corpus.preamble_document(), device)
    summary = cue_gap.summarize(items)
    print(f"[{cfg.name}] dev_bpb={dev_bpb:.4f}\n{cue_gap.format_table(summary)}", flush=True)
    record_inference(model, corpus, cfg.name, device, tx.max_new, probe_dir)
    run_dir = out_dir or Path("work/runs") / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if tr.save:
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, run_dir / "model.pt")
    (run_dir / "cue-gap.json").write_text(json.dumps({"summary": summary, "items": items}, indent=1), encoding="utf-8")
    report = {"name": cfg.name, "device": str(device), "elapsed_seconds": round(time.time() - t0, 1), "dev_bpb": dev_bpb,
              "curve": curve, "final_loss": last, "cue_gap": summary, "config": asdict(cfg)}
    (run_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Train a byte-text honey-world run from a JSON config.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None, help="override train.steps (smoke runs)")
    p.add_argument("--device", default=None, help="override train.device")
    p.add_argument("--name", default=None, help="override the run name")
    args = p.parse_args()
    cfg = RunConfig.from_json(args.config)
    over = {k: v for k, v in (("steps", args.steps), ("device", args.device)) if v is not None}
    cfg = RunConfig(args.name or cfg.name, cfg.model, cfg.task, type(cfg.train)(**{**asdict(cfg.train), **over}), cfg.text)
    run_text(cfg)


if __name__ == "__main__":
    main()
