"""Bounded StepJEPA trainer with config-driven execution, matched controls, and mandatory probes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
import torch
import torch.nn.functional as F

from .config import RunConfig, TaskConfig, TrainConfig
from .model import StepJEPAConfig, StepJEPAModel
from .probes import evaluate_mirrored_twins
from .tasks import encode_texts, generate_procedural_twins, generate_twins


def _make_twins(task: TaskConfig, split: str, count: int, hops: int, seed: int):
    if task.mode == "procedural":
        return generate_procedural_twins(split=split, count=count, hops=hops, seed=seed, split_mode=task.split)
    return generate_twins(split=split, count=count, hops=hops, seed=seed)


def run_from_config(cfg: RunConfig, out_dir: Path | None = None) -> dict:
    """Execute one RunConfig end-to-end, persist report.json + ID/OOD probes, and print results."""
    t0 = time.time()
    tc, tr = cfg.task, cfg.train
    torch.manual_seed(tr.seed)
    device = torch.device(tr.device)
    model = StepJEPAModel(cfg.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.lr, weight_decay=tr.weight_decay)

    train_twins = _make_twins(tc, "train", count=tc.train_pairs, hops=tc.hops, seed=tr.seed)
    eval_id = _make_twins(tc, "eval", count=tc.eval_pairs, hops=tc.hops, seed=tr.seed + 100)
    eval_ood = _make_twins(tc, "eval", count=tc.eval_pairs, hops=tc.hops + 1, seed=tr.seed + 200)

    rng = random.Random(tr.seed)
    model.train()
    last_ans, last_jepa, last_ctr, last_lm = 0.0, 0.0, 0.0, 0.0
    for step in range(1, tr.steps + 1):
        batch = [rng.choice(train_twins) for _ in range(tr.batch_size)]
        prompts = [t.prompt_a for t in batch] + [t.prompt_b for t in batch]
        labels = torch.tensor([t.label_a for t in batch] + [t.label_b for t in batch], device=device)
        tokens, lengths = encode_texts(prompts, tokenizer=tc.tokenizer, vocab_size=cfg.model.vocab_size, max_len=cfg.model.max_seq_len)
        out = model.rollout(tokens.to(device), lengths.to(device), max_steps=tc.hops)

        ans_loss = F.cross_entropy(out["logits"], labels)
        use_lm = tr.lm_weight > 0.0 and cfg.model.lm_head
        step_toks, step_lens = [], []
        if tr.jepa_weight > 0.0 or use_lm:
            for k in range(tc.hops):
                s_texts = [t.steps_a[k] for t in batch] + [t.steps_b[k] for t in batch]
                st, sl = encode_texts(s_texts, tokenizer=tc.tokenizer, vocab_size=cfg.model.vocab_size, max_len=cfg.model.max_seq_len)
                step_toks.append(st.to(device))
                step_lens.append(sl.to(device))
        if tr.jepa_weight > 0.0:
            j_loss = model.jepa_transition_loss(out["latents"], step_toks, step_lens, shuffle_control=tr.shuffle_control)
        else:
            j_loss = torch.tensor(0.0, device=device)

        c_loss = model.contrastive_twin_loss(out["latents"]) if tr.contrastive_weight > 0.0 else torch.tensor(0.0, device=device)
        lm_loss = model.lm_loss(out, step_toks, step_lens) if use_lm else torch.tensor(0.0, device=device)
        sadl_loss = model.sadl_supply_loss(out["latents"]) if cfg.model.sadl_weight > 0.0 else torch.tensor(0.0, device=device)
        int_loss = model.intent_loss(out["latents"], step_toks, step_lens) if cfg.model.intent_weight > 0.0 and tr.jepa_weight > 0.0 else torch.tensor(0.0, device=device)
        loss = ans_loss + tr.jepa_weight * j_loss + tr.contrastive_weight * c_loss + tr.lm_weight * lm_loss + cfg.model.sadl_weight * sadl_loss + cfg.model.intent_weight * int_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()

        last_ans, last_jepa, last_ctr, last_lm = ans_loss.item(), j_loss.item(), c_loss.item(), lm_loss.item()
        last_sadl, last_intent = sadl_loss.item(), int_loss.item()
        if step == 1 or step % max(1, tr.steps // 4) == 0:
            extras = f" | lm={last_lm:.4f}" if use_lm else ""
            if cfg.model.sadl_weight > 0.0:
                extras += f" | sadl={last_sadl:.4f}"
            if cfg.model.intent_weight > 0.0:
                extras += f" | intent={last_intent:.4f}"
            print(f"step={step:4d}/{tr.steps} | ans={last_ans:.4f} | jepa={last_jepa:.4f} | ctr={last_ctr:.4f}{extras}", flush=True)

    run_dir = out_dir or (Path("work/runs") / cfg.name)
    res_id = evaluate_mirrored_twins(model, eval_id, max_steps=tc.hops, device=device, out_path=run_dir / "probe-id.json", tag=f"{cfg.name}-ID(h={tc.hops})", tokenizer=tc.tokenizer)
    res_ood = evaluate_mirrored_twins(model, eval_ood, max_steps=tc.hops + 1, device=device, out_path=run_dir / "probe-ood.json", tag=f"{cfg.name}-OOD(h={tc.hops+1})", tokenizer=tc.tokenizer)

    report = {
        "name": cfg.name,
        "elapsed_seconds": round(time.time() - t0, 2),
        "final_loss": {"ans": round(last_ans, 5), "jepa": round(last_jepa, 5), "contrastive": round(last_ctr, 5)},
        "config": asdict(cfg),
        "id": res_id,
        "ood": res_ood,
    }
    if cfg.model.lm_head:
        report["final_loss"]["lm"] = round(last_lm, 5)
    if cfg.model.sadl_weight > 0.0:
        report["final_loss"]["sadl"] = round(last_sadl, 5)
    if cfg.model.intent_weight > 0.0:
        report["final_loss"]["intent"] = round(last_intent, 5)
    run_dir.mkdir(parents=True, exist_ok=True)
    if tr.save:
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)}, run_dir / "model.pt")
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_run(
    steps: int = 200,
    hops: int = 2,
    jepa_weight: float = 0.5,
    shuffle_control: bool = False,
    device_name: str = "cpu",
    seed: int = 7,
    out_dir: Path = Path("work/probes"),
    mode: str = "natural",
    contrastive_weight: float = 0.0,
) -> dict:
    tag = "stepjepa-shuf" if shuffle_control else ("stepjepa" if jepa_weight > 0 else "baseline-no-jepa")
    cfg = RunConfig(
        name=tag,
        model=StepJEPAConfig(),
        task=TaskConfig(mode=mode, hops=hops, train_pairs=256, eval_pairs=64),
        train=TrainConfig(
            steps=steps,
            jepa_weight=jepa_weight,
            contrastive_weight=contrastive_weight,
            shuffle_control=shuffle_control,
            device=device_name,
            seed=seed,
        ),
    )
    return run_from_config(cfg, out_dir=out_dir)


def main() -> None:
    p = argparse.ArgumentParser(description="Train StepJEPA from a JSON config or CLI flags.")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--mode", choices=["natural", "procedural"], default="procedural")
    p.add_argument("--jepa-weight", type=float, default=0.5)
    p.add_argument("--contrastive-weight", type=float, default=0.0)
    p.add_argument("--shuffle-control", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if args.config is not None:
        run_from_config(RunConfig.from_json(args.config))
    else:
        train_run(
            steps=args.steps,
            hops=args.hops,
            mode=args.mode,
            jepa_weight=args.jepa_weight,
            contrastive_weight=args.contrastive_weight,
            shuffle_control=args.shuffle_control,
            device_name=args.device,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
