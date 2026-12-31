"""Evaluate an Ouro looped TiledModel on variable-hop (1..4), BRK-ABSENT, and unseen HOP5/HOP6-ZEROSHOT probes."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.hierarchy import hierarchical_predict
from honey_world.tiles.train import WINDOW, dev_bits

ANS_RE = re.compile(r"ANS:\s*([A-Za-z0-9_-]+)")


def _extract_ans(text: str) -> str:
    m = ANS_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip().split()[0] if text.strip() else ""


@torch.no_grad()
def _generate(
    model,
    prompt: str,
    device: torch.device,
    max_new: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.9,
    halt_mode: str = "ouro",
    fixed_steps: int | None = None,
) -> tuple[str, float]:
    seq = list(prompt.encode("utf-8"))
    start_len = len(seq)
    steps_log: list[int] = []
    for _ in range(max_new):
        x = torch.tensor([seq[-WINDOW:]], dtype=torch.long, device=device)
        logits, st = hierarchical_predict(model, x, halt_mode=halt_mode, fixed_steps=fixed_steps)
        steps_log.append(st)
        row = logits[0, -1]
        if temperature > 0.0:
            probs = torch.softmax(row / temperature, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cdf = sorted_p.cumsum(dim=-1)
            keep = cdf - sorted_p <= top_p
            sorted_p = sorted_p * keep
            sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-12)
            nxt = int(sorted_i[torch.multinomial(sorted_p, 1).item()].item())
        else:
            nxt = int(row.argmax().item())
        seq.append(nxt)
        if nxt == 0x0A:
            break
    text = decode(seq[start_len:]).split("\n", 1)[0]
    mean_st = float(sum(steps_log) / max(len(steps_log), 1))
    return text, mean_st


def evaluate(
    run_dir: Path,
    probes_path: Path,
    corpus_path: Path,
    device: torch.device,
    resident: int = 2,
    l2_tiles: int = 0,
    max_new: int = 96,
) -> dict:
    model = load(run_dir / "pages", capacity=resident, l2_tiles=l2_tiles, packed_slab=True)
    model.core.to(device)
    model.cache.device = device
    if model.deliberation is not None:
        model.deliberation.to(device)
    if model.patcher is not None:
        model.patcher.to(device)

    corpus = ByteCorpus.from_path(str(corpus_path), WINDOW, 0.02)
    bpb = dev_bits(model, corpus, device)
    data = json.loads(probes_path.read_text(encoding="utf-8"))

    summary: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}
    for cat, items in data["categories"].items():
        correct = 0
        depths: list[float] = []
        cat_samples: list[dict] = []
        for idx, item in enumerate(items):
            gen, d_mean = _generate(model, item["prompt"], device, max_new=max_new, temperature=0.0, halt_mode="ouro")
            pred = _extract_ans(gen)
            ok = pred == item["expected"]
            correct += int(ok)
            depths.append(d_mean)
            if idx == 0:
                nuc, d_nuc = _generate(
                    model, item["prompt"], device, max_new=max_new, temperature=0.8, top_p=0.9, halt_mode="ouro",
                )
                cat_samples.append({
                    "prompt": item["prompt"],
                    "expected": item["expected"],
                    "pred": pred,
                    "greedy": gen,
                    "nucleus": nuc,
                    "mean_depth_greedy": round(d_mean, 2),
                    "mean_depth_nucleus": round(d_nuc, 2),
                })
        total = len(items)
        summary[cat] = {
            "exact_match_pct": round(100.0 * correct / max(total, 1), 1),
            "correct": correct,
            "total": total,
            "mean_depth": round(sum(depths) / max(len(depths), 1), 2),
        }
        samples[cat] = cat_samples

    ablation_cats = ("HOP2", "HOP4-FWD", "HOP5-ZEROSHOT", "HOP6-ZEROSHOT")
    depth_ablation: dict[str, dict[str, float]] = {}
    for cat in ablation_cats:
        items = data["categories"][cat]
        row: dict[str, float] = {}
        for t_fix in (1, 2, 3, 4, 5, 6):
            c_t = 0
            for item in items:
                gen, _ = _generate(model, item["prompt"], device, max_new=max_new, temperature=0.0, fixed_steps=t_fix)
                if _extract_ans(gen) == item["expected"]:
                    c_t += 1
            row[f"T={t_fix}"] = round(100.0 * c_t / max(len(items), 1), 1)
        depth_ablation[cat] = row

    result = {
        "run_dir": str(run_dir),
        "dev_bpb": round(bpb, 4),
        "summary": summary,
        "depth_ablation": depth_ablation,
        "samples": samples,
    }
    (run_dir / "varhop_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Ouro looped TiledModel on variable-hop probes.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path, default=Path("work/corpora/gi-varhop-openvocab-v1/varhop_probes.json"))
    p.add_argument("--corpus", type=Path, default=Path("work/corpora/gi-varhop-openvocab-v1/train.txt"))
    p.add_argument("--device", default="auto")
    p.add_argument("--resident", type=int, default=2)
    p.add_argument("--l2-tiles", type=int, default=0)
    p.add_argument("--max-new", type=int, default=96)
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(args.run_dir, args.probes, args.corpus, torch.device(hw.device), args.resident, args.l2_tiles, args.max_new)
    print(f"### Variable-Hop Ouro Probe Eval: `{args.run_dir.name}` (`dev_bpb={res['dev_bpb']:.4f}`)\n")
    print("| Category | Adaptive EM (%) | Correct / Total | Mean Halt Depth |")
    print("| :--- | ---: | ---: | ---: |")
    for cat, st in res["summary"].items():
        print(f"| `{cat}` | {st['exact_match_pct']:.1f}% | {st['correct']}/{st['total']} | {st['mean_depth']:.2f} |")
    print("\n#### Fixed-Depth Ablation (Test-Time Extrapolation `T=1..6`)\n")
    print("| Category | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cat, row in res["depth_ablation"].items():
        print(f"| `{cat}` | {row['T=1']:.1f}% | {row['T=2']:.1f}% | {row['T=3']:.1f}% | {row['T=4']:.1f}% | {row['T=5']:.1f}% | {row['T=6']:.1f}% |")
    print("\n#### Verbatim Samples (Adaptive Ouro)")
    for cat, items in res["samples"].items():
        s = items[0]
        print(f"- **{cat}** (`exp={s['expected']!r}`, `pred={s['pred']!r}`, `d={s['mean_depth_greedy']:.2f}`): `{s['prompt']}`")
        print(f"  - greedy (T=0.0): `{s['greedy']}`")
        print(f"  - nucleus (T=0.8, p=0.9, d={s['mean_depth_nucleus']:.2f}): `{s['nucleus']}`")


if __name__ == "__main__":
    main()
