"""Evaluate a ground-up TiledModel checkpoint on dev_bpb and the 6-probe gi-circuits-v1 suite."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.infer import predict
from honey_world.tiles.train import WINDOW, dev_bits

ANS_RE = re.compile(r"ANS:\s*([A-Za-z0-9_-]+)")


def _generate(model, prompt: str, max_new: int, device: torch.device,
              temperature: float = 0.0, top_p: float = 0.9) -> str:
    seq = list(prompt.encode("utf-8"))
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([seq[-WINDOW:]], dtype=torch.long, device=device)
            if getattr(model, "patcher", None) is not None or getattr(model, "deliberation", None) is not None:
                from honey_world.tiles.hierarchy import hierarchical_predict
                logits, _ = hierarchical_predict(model, x)
            else:
                logits = predict(model, x)
            nxt_logits = logits[0, -1]
            if temperature > 0.0:
                probs = F.softmax(nxt_logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                mask = cdf - sorted_p > top_p
                sorted_p[mask] = 0.0
                sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-12)
                nxt = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
            else:
                nxt = int(nxt_logits.argmax().item())
            seq.append(nxt)
            if nxt == 10 and len(seq) > len(prompt) + 4:  # stop at newline
                break
    return decode(seq[len(prompt.encode("utf-8")) :])


def _extract_ans(gen: str) -> str:
    m = ANS_RE.search(gen)
    return m.group(1) if m else ""


def evaluate(run_dir: Path, probes_path: Path, corpus_path: Path, device: torch.device,
             max_new: int = 48, temperature: float = 0.0, top_p: float = 0.9,
             resident: int = 8, l2_tiles: int = 16) -> dict:
    pages_dir = run_dir / "pages"
    model = load(pages_dir, capacity=resident, l2_tiles=l2_tiles, packed_slab=(pages_dir / "tiles.slab").exists())
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)

    corpus = ByteCorpus.from_path(str(corpus_path), WINDOW, 0.02)
    bpb = round(dev_bits(model, corpus, device), 4)
    probes = json.loads(probes_path.read_text(encoding="utf-8"))

    summary: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}
    for cat, items in probes["categories"].items():
        correct, self_loops, total = 0, 0, len(items)
        cat_samples: list[dict] = []
        for idx, item in enumerate(items):
            gen = _generate(model, item["prompt"], max_new, device, temperature=temperature, top_p=top_p)
            pred = _extract_ans(gen)
            exp = item.get("expected", "")
            hop1 = item.get("hop1")
            ok = (pred == exp) if exp else bool(gen.strip())
            is_loop = bool(hop1 and pred == hop1 and pred != exp)
            correct += int(ok)
            self_loops += int(is_loop)
            if idx < 2:
                cat_samples.append({
                    "prompt": item["prompt"], "expected": exp, "pred": pred,
                    "ok": ok, "self_loop": is_loop, "generated": gen.strip(),
                })
        summary[cat] = {
            "exact_match_pct": round(100.0 * correct / max(total, 1), 1),
            "self_loop_pct": round(100.0 * self_loops / max(total, 1), 1),
            "correct": correct,
            "total": total,
        }
        samples[cat] = cat_samples

    result = {
        "run_dir": str(run_dir),
        "dev_bpb": bpb,
        "temperature": temperature,
        "summary": summary,
        "samples": samples,
    }
    out_path = run_dir / "probes_eval.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate TiledModel on gi-circuits-v1 probes.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--corpus", type=Path, default=Path("work/corpora/gi-circuits-v1/train.txt"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0=greedy; >0 enables nucleus sampling.")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--resident", type=int, default=8)
    p.add_argument("--l2-tiles", type=int, default=16)
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(
        args.run_dir, args.probes, args.corpus, torch.device(hw.device),
        max_new=args.max_new, temperature=args.temperature, top_p=args.top_p,
        resident=args.resident, l2_tiles=args.l2_tiles,
    )
    print(f"### Ground-Up Probe Eval: `{args.run_dir.name}` (`dev_bpb={res['dev_bpb']:.4f}`)\n")
    print("| Category | Exact Match (%) | Self-Loop Hop-1 (%) | Correct / Total |")
    print("| :--- | ---: | ---: | ---: |")
    for cat, stats in res["summary"].items():
        print(f"| `{cat}` | {stats['exact_match_pct']:.1f}% | {stats['self_loop_pct']:.1f}% | {stats['correct']}/{stats['total']} |")
    print("\n#### Verbatim Samples")
    for cat, items in res["samples"].items():
        s = items[0]
        print(f"- **{cat}** (`exp={s['expected']!r}`, `pred={s['pred']!r}`): `{s['prompt']}` -> `{s['generated']}`")


if __name__ == "__main__":
    main()
