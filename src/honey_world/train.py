"""Bounded StepJEPA trainer with matched shuffle-control and mandatory mirrored-twin probes."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import torch
import torch.nn.functional as F

from .model import StepJEPAConfig, StepJEPAModel
from .probes import evaluate_mirrored_twins
from .tasks import encode_bytes, generate_twins


def train_run(
    steps: int = 200,
    hops: int = 2,
    jepa_weight: float = 0.5,
    shuffle_control: bool = False,
    device_name: str = "cpu",
    seed: int = 7,
    out_dir: Path = Path("work/probes"),
) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device_name)
    cfg = StepJEPAConfig()
    model = StepJEPAModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    train_twins = generate_twins("train", count=256, hops=hops, seed=seed)
    eval_id = generate_twins("eval", count=64, hops=hops, seed=seed + 100)
    eval_ood = generate_twins("eval", count=64, hops=hops + 1, seed=seed + 200)

    rng = random.Random(seed)
    model.train()
    for step in range(1, steps + 1):
        batch = [rng.choice(train_twins) for _ in range(16)]
        prompts = [t.prompt_a for t in batch] + [t.prompt_b for t in batch]
        labels = torch.tensor([t.label_a for t in batch] + [t.label_b for t in batch], device=device)
        tokens, lengths = encode_bytes(prompts, max_len=cfg.max_seq_len)
        out = model.rollout(tokens.to(device), lengths.to(device), max_steps=hops)

        ans_loss = F.cross_entropy(out["logits"], labels)
        if jepa_weight > 0.0:
            step_toks, step_lens = [], []
            for k in range(hops):
                s_texts = [t.steps_a[k] for t in batch] + [t.steps_b[k] for t in batch]
                st, sl = encode_bytes(s_texts, max_len=cfg.max_seq_len)
                step_toks.append(st.to(device))
                step_lens.append(sl.to(device))
            j_loss = model.jepa_transition_loss(out["latents"], step_toks, step_lens, shuffle_control=shuffle_control)
        else:
            j_loss = torch.tensor(0.0, device=device)

        loss = ans_loss + jepa_weight * j_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()

        if step == 1 or step % max(1, steps // 4) == 0:
            print(f"step={step:4d}/{steps} | ans={ans_loss.item():.4f} | jepa={j_loss.item():.4f}", flush=True)

    tag = "stepjepa-shuf" if shuffle_control else ("stepjepa" if jepa_weight > 0 else "baseline-no-jepa")
    res_id = evaluate_mirrored_twins(model, eval_id, max_steps=hops, device=device, out_path=out_dir / f"{tag}-id.json", tag=f"{tag}-ID(h={hops})")
    res_ood = evaluate_mirrored_twins(model, eval_ood, max_steps=hops + 1, device=device, out_path=out_dir / f"{tag}-ood.json", tag=f"{tag}-OOD(h={hops+1})")
    return {"id": res_id, "ood": res_ood}


def main() -> None:
    p = argparse.ArgumentParser(description="Train StepJEPA and run mirrored-twin probes.")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--jepa-weight", type=float, default=0.5)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    train_run(
        steps=args.steps,
        hops=args.hops,
        jepa_weight=args.jepa_weight,
        shuffle_control=args.shuffle_control,
        device_name=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
