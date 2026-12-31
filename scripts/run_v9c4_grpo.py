"""Run Arm V9-C4: Stage-4 Constitutional Verifier Local GRPO / RLVR vs matched CE-only continuation."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus
from honey_world.tiles.checkpoint import load, save_train_state
from honey_world.tiles.continual import ContinualConfig, wsd_lr
from honey_world.tiles.rlvr import RLVRConfig, grpo_step
from honey_world.tiles.train import WINDOW, dev_bits


def extract_train_items(train_path: Path, probes_path: Path) -> list[tuple[str, str, str]]:
    """Extract training-only `(prompt, expected, kind)` items from py-fim-ast-v1 with strict zero probe overlap."""
    probes_data = json.loads(probes_path.read_text(encoding="utf-8"))["categories"]
    probe_prompts = {it["prompt"] for items in probes_data.values() for it in items}
    probe_expected = {it["expected"].strip() for items in probes_data.values() for it in items if it.get("expected", "").strip()}

    raw = train_path.read_text(encoding="utf-8")
    items: list[tuple[str, str, str]] = []
    seen_overlap = 0
    for block in raw.split("<END>"):
        s = block.strip()
        if not s:
            continue
        if "<BUG>" in s and "<FIX>\n" in s:
            start = s.find("<BUG>")
            s = s[start:]
            idx = s.find("<FIX>\n")
            if idx < 0:
                continue
            prompt = s[: idx + len("<FIX>\n")]
            expected = s[idx + len("<FIX>\n") :].rstrip("\n")
            kind = "BUG-FIX"
        elif "<PRE>" in s and "<MID>\n" in s:
            start = s.find("<PRE>")
            s = s[start:]
            idx = s.find("<MID>\n")
            if idx < 0:
                continue
            prompt = s[: idx + len("<MID>\n")]
            expected = s[idx + len("<MID>\n") :].split("\n", 1)[0]
            kind = "REPO-FIM" if ("self." in prompt or "import " in prompt or "honey_world" in prompt) else "SYNTH-FIM"
        else:
            continue
        if not expected.strip() or len(prompt.encode("utf-8")) > 210:
            continue
        if prompt in probe_prompts:
            seen_overlap += 1
            continue
        if kind != "REPO-FIM" and expected.strip() in probe_expected:
            continue
        items.append((prompt, expected, kind))
    assert not any(p in probe_prompts for p, _, _ in items), "Probe prompt leaked into extracted GRPO items!"
    assert len(items) >= 100, f"Too few GRPO train items extracted: {len(items)}"
    return items


def main() -> None:
    p = argparse.ArgumentParser(description="Run V9-C4 matched CE-only vs local GRPO/RLVR continuation.")
    p.add_argument("--mode", choices=["ce", "grpo"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--out-root", type=Path, default=Path("work/runs"))
    p.add_argument("--corpus", type=Path, default=Path("work/corpora/py-fim-ast-v1/train.txt"))
    p.add_argument("--probes", type=Path, default=Path("work/corpora/py-fim-ast-v1/fim_probes.json"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--resident", type=int, default=8)
    p.add_argument("--l2-tiles", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--ce-anchor-every", type=int, default=2, help="Run 1 CE anchor step every N GRPO steps.")
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    device = torch.device(hw.device)
    run_dir = args.out_root / args.out
    pages_dir = run_dir / "pages"
    assert (pages_dir / "core.pt").exists(), f"Seed checkpoint missing at {pages_dir}/core.pt"

    model = load(pages_dir, capacity=args.resident, l2_tiles=args.l2_tiles, packed_slab=True)
    model.core.to(device)
    model.cache.device = device
    model.tile_opt = "muon8"
    model.grad_clip = 1.0
    model.lr = args.lr

    corpus = ByteCorpus.from_path(str(args.corpus), WINDOW, 0.02)
    train_items = extract_train_items(args.corpus, args.probes)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    c_cfg = ContinualConfig(wsd_warmup=20, wsd_stable=max(1, args.steps - 100), wsd_decay=min(80, args.steps // 5))
    rlvr_cfg = RLVRConfig(group_size=args.group_size, temperature=args.temperature, max_new=args.max_new, window=WINDOW)

    # Balance sampling across BUG-FIX, SYNTH-FIM, and REPO-FIM.
    by_kind: dict[str, list[tuple[str, str, str]]] = {}
    for it in train_items:
        by_kind.setdefault(it[2], []).append(it)
    kinds = sorted(by_kind.keys())

    started = time.monotonic()
    curve = []
    grpo_attempted = grpo_updated = grpo_skipped = 0
    reward_hist: list[float] = []
    step_s: list[float] = []
    best_bpb = dev_bits(model, corpus, device)
    print(f"[v9-c4:{args.mode}] start dev_bpb={best_bpb:.4f} items={ {k: len(v) for k, v in by_kind.items()} }", flush=True)

    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        model.lr = wsd_lr(args.lr, step, c_cfg)
        if args.mode == "grpo" and (step % max(1, args.ce_anchor_every) != 0):
            kind = kinds[step % len(kinds)]
            prompt, expected, k_name = rng.choice(by_kind[kind])
            out = grpo_step(model, prompt, expected, k_name, rlvr_cfg, device, step_seed=args.seed * 100000 + step * 17)
            grpo_attempted += 1
            reward_hist.append(out["mean_reward"])
            if out["skipped"]:
                grpo_skipped += 1
            else:
                grpo_updated += 1
        else:
            x = corpus.sample_batch(np_rng, args.batch).to(device)
            model.step(x)
        step_s.append(time.monotonic() - t0)

        if step % args.eval_every == 0 or step == args.steps:
            bpb = dev_bits(model, corpus, device)
            if bpb < best_bpb:
                best_bpb = bpb
            mean_r = round(float(np.mean(reward_hist[-50:])), 3) if reward_hist else 0.0
            elapsed = time.monotonic() - started
            rec = {
                "step": step,
                "dev_bpb": round(bpb, 4),
                "lr": round(model.lr, 7),
                "mean_reward_50": mean_r,
                "grpo_updated": grpo_updated,
                "grpo_skipped": grpo_skipped,
                "elapsed_s": round(elapsed, 1),
            }
            curve.append(rec)
            print(f"step {step}/{args.steps} dev_bpb={bpb:.4f} lr={model.lr:.2e} r50={mean_r:.3f} upd={grpo_updated} skip={grpo_skipped} elapsed={elapsed:.1f}s", flush=True)
            model.save(pages_dir)
            save_train_state(pages_dir, {
                "global_step": step,
                "best_bpb": best_bpb,
                "lr_damp": 1.0,
                "skipped_steps": grpo_skipped,
                "rollbacks": 0,
                "curve": curve,
            })

    report = {
        "mode": args.mode,
        "steps": args.steps,
        "best_dev_bpb": round(best_bpb, 4),
        "final_dev_bpb": curve[-1]["dev_bpb"],
        "grpo_attempted": grpo_attempted,
        "grpo_updated": grpo_updated,
        "grpo_skipped": grpo_skipped,
        "mean_reward": round(float(np.mean(reward_hist)), 4) if reward_hist else None,
        "mean_step_seconds": round(float(np.mean(step_s)), 3),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "curve": curve,
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[v9-c4:{args.mode}] DONE {json.dumps({k: v for k, v in report.items() if k != 'curve'})}", flush=True)


if __name__ == "__main__":
    main()
