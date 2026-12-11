"""Mirrored-twin probe harness: cue effect (bits), |blind| prior, both-correct, and halt depth."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import torch
import torch.nn.functional as F

from .model import StepJEPAModel
from .tasks import MirroredTwin, encode_texts


@torch.no_grad()
def evaluate_mirrored_twins(
    model: StepJEPAModel,
    twins: list[MirroredTwin],
    max_steps: int,
    device: torch.device,
    out_path: Path | None = None,
    tag: str = "eval",
    tokenizer: str = "byte",
) -> dict:
    """Score mirrored twins, persist JSON if `out_path` is given, and print a concise readout."""
    model.eval()
    prompts = [t.prompt_a for t in twins] + [t.prompt_b for t in twins]
    tokens, lengths = encode_texts(prompts, tokenizer=tokenizer, vocab_size=model.cfg.vocab_size, max_len=model.cfg.max_seq_len)
    out = model.rollout(tokens.to(device), lengths.to(device), max_steps=max_steps)
    log_probs = F.log_softmax(out["logits"], dim=-1).cpu()
    steps = out["expected_steps"].cpu()

    n = len(twins)
    cue_effects, blinds = [], []
    correct_items, both_correct = 0, 0
    samples = []

    for i, twin in enumerate(twins):
        lp_a, lp_b = log_probs[i], log_probs[i + n]
        # Margin in bits: log2 P(good) - log2 P(bad)
        margin_a = float((lp_a[twin.label_a] - lp_a[1 - twin.label_a]) / math.log(2))
        margin_b = float((lp_b[twin.label_b] - lp_b[1 - twin.label_b]) / math.log(2))
        cue_effects.append((margin_a + margin_b) / 2.0)
        blinds.append(abs(margin_a - margin_b) / 2.0)
        ok_a, ok_b = margin_a > 0, margin_b > 0
        correct_items += int(ok_a) + int(ok_b)
        both_correct += int(ok_a and ok_b)
        if i < 2:
            samples.append({
                "pair_id": twin.pair_id,
                "prompt_a": twin.prompt_a,
                "margin_a_bits": round(margin_a, 3),
                "margin_b_bits": round(margin_b, 3),
                "halt_a": round(float(steps[i]), 2),
                "halt_b": round(float(steps[i + n]), 2),
            })

    mean_eff = statistics.mean(cue_effects)
    err_eff = statistics.stdev(cue_effects) / math.sqrt(len(cue_effects)) if len(cue_effects) > 1 else 0.0
    result = {
        "tag": tag,
        "pairs": n,
        "max_steps": max_steps,
        "accuracy": correct_items / (2 * n),
        "both_correct": both_correct,
        "both_rate": both_correct / n,
        "cue_effect_bits": mean_eff,
        "cue_effect_se": err_eff,
        "blind_prior_bits": statistics.mean(blinds),
        "mean_halt_steps": float(steps.mean().item()),
        "samples": samples,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"[{tag}] acc={result['accuracy']*100:.1f}% | both={both_correct}/{n} | "
        f"cue_effect={mean_eff:+.3f}±{err_eff:.3f} bits | |blind|={result['blind_prior_bits']:.3f} | "
        f"halt={result['mean_halt_steps']:.2f}/{max_steps}",
        flush=True,
    )
    return result
