"""Evaluate cross-window DeltaPheromoneField recall: WARM vs ZERO vs SHUFFLED Window-1 fast state."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from honey_world.hardware import detect_hardware
from honey_world.text_data import decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.infer import commit_window_fast_state, generate_fast, predict

ANS_RE = re.compile(r"ANS:\s*([A-Za-z0-9_-]+)")
LN2 = math.log(2.0)


def _extract_ans(gen: str) -> str:
    m = ANS_RE.search(gen)
    return m.group(1) if m else ""


@torch.no_grad()
def _answer_span_bpb(model, win2: str, prompt: str, device: torch.device) -> float:
    raw = win2.encode("ascii")
    nl = raw.find(b"\n")
    end_idx = nl if nl > 0 else len(raw)
    toks = torch.tensor([list(raw[:end_idx])], dtype=torch.long, device=device)
    p_len = len(prompt.encode("ascii"))
    logits = predict(model, toks[:, :-1])
    losses = F.cross_entropy(logits[0, p_len - 1 :], toks[0, p_len:], reduction="mean")
    return float(losses.item()) / LN2


def _decode_win2(model, prompt: str, max_new: int, temperature: float = 0.0, top_p: float = 0.9) -> str:
    p_bytes = list(prompt.encode("ascii"))
    out = generate_fast(
        model, p_bytes, max_new=max_new, width=256,
        temperature=temperature, top_p=top_p if temperature > 0.0 else 1.0,
        stop_on_newline=True, sticky_decode_span=8,
        reset_memory=False, live_memory=False,
    )
    return decode(out).strip()


def evaluate(run_dir: Path, probes_path: Path, device: torch.device,
             resident: int = 16, l2_tiles: int = 16, max_new: int = 44) -> dict:
    pages = run_dir / "pages"
    model = load(pages, capacity=resident, l2_tiles=l2_tiles, packed_slab=(pages / "tiles.slab").exists())
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)

    data = json.loads(probes_path.read_text(encoding="utf-8"))
    flat_win1: list[torch.Tensor] = []
    for items in data["categories"].values():
        for it in items:
            flat_win1.append(torch.tensor([list(it["win1"].encode("ascii"))], dtype=torch.long, device=device))

    summary: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}
    g_idx = 0
    all_bpb = {"WARM": [], "ZERO": [], "SHUFFLED": []}

    for cat, items in data["categories"].items():
        cat_stats = {cond: {"correct": 0, "total": len(items), "bpb": []} for cond in ("WARM", "ZERO", "SHUFFLED")}
        cat_samples: list[dict] = []
        for idx, item in enumerate(items):
            w1 = flat_win1[g_idx]
            w1_shuf = flat_win1[(g_idx + 1) % len(flat_win1)]
            g_idx += 1
            prompt, exp = item["prompt"], item["expected"]

            # 1. WARM (matching Window 1 committed into S_tile)
            model.reset_fast_state(1)
            commit_window_fast_state(model, w1, commit_from=0)
            bpb_w = _answer_span_bpb(model, item["win2"], prompt, device)
            gen_w = _decode_win2(model, prompt, max_new, temperature=0.0)
            pred_w = _extract_ans(gen_w)
            cat_stats["WARM"]["bpb"].append(bpb_w)
            cat_stats["WARM"]["correct"] += int(pred_w == exp)
            all_bpb["WARM"].append(bpb_w)
            nuc_w = _decode_win2(model, prompt, max_new, temperature=0.8, top_p=0.9) if idx == 0 else None

            # 2. ZERO (empty S_tile — pure Window 2 baseline)
            model.reset_fast_state(1)
            bpb_z = _answer_span_bpb(model, item["win2"], prompt, device)
            gen_z = _decode_win2(model, prompt, max_new, temperature=0.0)
            pred_z = _extract_ans(gen_z)
            cat_stats["ZERO"]["bpb"].append(bpb_z)
            cat_stats["ZERO"]["correct"] += int(pred_z == exp)
            all_bpb["ZERO"].append(bpb_z)

            # 3. SHUFFLED (wrong Window 1 committed into S_tile)
            model.reset_fast_state(1)
            commit_window_fast_state(model, w1_shuf, commit_from=0)
            bpb_s = _answer_span_bpb(model, item["win2"], prompt, device)
            gen_s = _decode_win2(model, prompt, max_new, temperature=0.0)
            pred_s = _extract_ans(gen_s)
            cat_stats["SHUFFLED"]["bpb"].append(bpb_s)
            cat_stats["SHUFFLED"]["correct"] += int(pred_s == exp)
            all_bpb["SHUFFLED"].append(bpb_s)

            if idx == 0:
                cat_samples.append({
                    "facts": item["win1"].split("\n", 1)[0],
                    "prompt": prompt,
                    "expected": exp,
                    "warm_greedy": gen_w,
                    "warm_nucleus": nuc_w,
                    "zero_greedy": gen_z,
                    "shuffled_greedy": gen_s,
                    "warm_bpb": round(bpb_w, 4),
                    "zero_bpb": round(bpb_z, 4),
                    "shuffled_bpb": round(bpb_s, 4),
                })

        summary[cat] = {
            cond: {
                "exact_match_pct": round(100.0 * d["correct"] / max(d["total"], 1), 1),
                "correct": d["correct"],
                "total": d["total"],
                "mean_bpb": round(sum(d["bpb"]) / max(len(d["bpb"]), 1), 4),
            }
            for cond, d in cat_stats.items()
        }
        samples[cat] = cat_samples

    overall = {cond: round(sum(v) / max(len(v), 1), 4) for cond, v in all_bpb.items()}
    result = {"run_dir": str(run_dir), "overall_bpb": overall, "summary": summary, "samples": samples}
    (run_dir / "xwin_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate cross-window DeltaPheromoneField recall.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path, default=Path("work/corpora/gi-xwin-hop2-v1/xwin_probes.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--resident", type=int, default=16)
    p.add_argument("--l2-tiles", type=int, default=16)
    p.add_argument("--max-new", type=int, default=44)
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(args.run_dir, args.probes, torch.device(hw.device), resident=args.resident, l2_tiles=args.l2_tiles, max_new=args.max_new)
    ov = res["overall_bpb"]
    print(f"### Cross-Window Memory Eval: `{args.run_dir.name}`\n")
    print(f"**Overall answer-span bpb:** `WARM={ov['WARM']:.4f}` | `ZERO={ov['ZERO']:.4f}` | `SHUFFLED={ov['SHUFFLED']:.4f}`\n")
    print("| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |")
    print("| :--- | ---: | ---: | ---: |")
    for cat, st in res["summary"].items():
        w, z, s = st["WARM"], st["ZERO"], st["SHUFFLED"]
        print(f"| `{cat}` | {w['exact_match_pct']:.1f}% ({w['mean_bpb']:.3f}) | {z['exact_match_pct']:.1f}% ({z['mean_bpb']:.3f}) | {s['exact_match_pct']:.1f}% ({s['mean_bpb']:.3f}) |")
    print("\n#### Verbatim Samples (idx 0 per category)")
    for cat, items in res["samples"].items():
        s = items[0]
        print(f"- **{cat}** (`{s['facts']}`, `exp={s['expected']!r}`): `{s['prompt']}`")
        print(f"  - WARM greedy (`{s['warm_bpb']:.3f}` bpb): `{s['warm_greedy']}`")
        print(f"  - WARM nucleus (T=0.8, p=0.9): `{s['warm_nucleus']}`")
        print(f"  - ZERO greedy (`{s['zero_bpb']:.3f}` bpb): `{s['zero_greedy']}`")
        print(f"  - SHUF greedy (`{s['shuffled_bpb']:.3f}` bpb): `{s['shuffled_greedy']}`")


if __name__ == "__main__":
    main()
