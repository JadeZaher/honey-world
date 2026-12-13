"""Inference recording for byte-text runs (AGENTS rule 8): greedy + nucleus continuations of fixed prompts."""
from __future__ import annotations

import json
from pathlib import Path
import torch

from .model import StepJEPAModel
from .text_data import ByteCorpus, decode

FIXED_PROMPTS = ["Once upon a time", "One day, a little girl named Lily", "Tom and his dog went to the", "The sun was"]


@torch.no_grad()
def generate_bytes(
    model: StepJEPAModel, prompt: bytes, max_new: int, device: torch.device,
    top_p: float = 1.0, temperature: float = 0.0, seed: int = 0,
) -> list[int]:
    """Greedy (temperature 0) or nucleus (top-p) sampling over bytes; the prompt is left-cropped to the window."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    seq = list(prompt)
    for _ in range(max_new):
        x = torch.tensor([seq[-model.cfg.max_seq_len :]], device=device)
        h = model.backbone.forward_embeddings(model.backbone.tok_emb(x))
        logits = model.lm_logits(h[:, -1]).squeeze(0)[:256].cpu()  # byte ids only; PAD is never emitted
        if temperature <= 0.0:
            seq.append(int(logits.argmax()))
            continue
        probs, order = torch.softmax(logits / temperature, dim=-1).sort(descending=True)
        keep = (probs.cumsum(0) - probs) < top_p  # nucleus: smallest prefix with mass >= top_p
        probs = probs * keep
        seq.append(int(order[torch.multinomial(probs / probs.sum(), 1, generator=gen)]))
    model.train(was_training)
    return seq[len(prompt) :]


def record_inference(
    model: StepJEPAModel, corpus: ByteCorpus, run: str, device: torch.device, max_new: int, out_dir: Path = Path("work/probes"),
) -> dict:
    """Generate for the four fixed prompts plus one 512-byte in-corpus prompt, save JSON, print everything."""
    prompts = {text: text.encode() for text in FIXED_PROMPTS}
    prompts["<in-corpus 512 B train prompt>"] = corpus.train_slice(max(0, corpus.dev_start // 2 - 256), 512)
    record = {"run": run, "max_new": max_new, "samples": []}
    for label, raw in prompts.items():
        greedy = decode(generate_bytes(model, raw, max_new, device))
        nucleus = decode(generate_bytes(model, raw, max_new, device, top_p=0.9, temperature=0.8, seed=1))
        shown = label if len(raw) < 100 else decode(list(raw[-80:]))
        record["samples"].append({"prompt": decode(list(raw)), "greedy": greedy, "nucleus": nucleus})
        print(f"--- prompt: {shown!r}\n  greedy : {greedy!r}\n  nucleus: {nucleus!r}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"inference-{run}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record
