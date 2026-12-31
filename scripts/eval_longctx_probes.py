"""Evaluate a flat (WINDOW=256) or H-Net patched (WINDOW=1024) TiledModel on long-context hop-2 probes."""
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
from honey_world.tiles.infer import commit_window_fast_state, generate_fast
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
    window: int,
    max_new: int = 56,
    temperature: float = 0.0,
    top_p: float = 0.9,
    use_episodic: bool = True,
) -> tuple[str, float]:
    patcher = getattr(model, "patcher", None)
    delib = getattr(model, "deliberation", None)
    if patcher is None and delib is None:
        raw_bytes = list(prompt.encode("utf-8"))
        if getattr(model, "episodic_mem", None) is not None:
            model.reset_fast_state(1)
            if use_episodic and len(raw_bytes) > window:
                # Stream every evicted prefix chunk [0:256], [256:512], ... into Titans-MAC.
                # Keep the final <= window bytes as the live attention window.
                n_tail = len(raw_bytes) % window
                if n_tail == 0:
                    n_tail = window
                prefix = raw_bytes[:-n_tail]
                tail = raw_bytes[-n_tail:]
                for off in range(0, len(prefix), window):
                    chunk = prefix[off : off + window]
                    commit_window_fast_state(model, torch.tensor([chunk], dtype=torch.long, device=device), commit_from=0)
            else:
                tail = raw_bytes[-window:]
            raw = generate_fast(
                model, tail, max_new=max_new, width=window,
                temperature=temperature, top_p=top_p,
                reset_memory=False, live_memory=False,
            )
            return decode(raw).split("\n", 1)[0], 1.0
        raw = generate_fast(model, raw_bytes[-window:], max_new=max_new, temperature=temperature, top_p=top_p)
        return decode(raw).split("\n", 1)[0], 1.0

    seq = list(prompt.encode("utf-8"))
    start_len = len(seq)
    ratios: list[float] = []
    for _ in range(max_new):
        x = torch.tensor([seq[-window:]], dtype=torch.long, device=device)
        if patcher is not None and not ratios:
            bnds = patcher.patch_boundaries(x)
            ratios.append(x.size(1) / max(len(bnds[0]), 1))
        logits, _ = hierarchical_predict(model, x)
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
    ratio = float(sum(ratios) / max(len(ratios), 1)) if ratios else 1.0
    return text, ratio


def evaluate(
    run_dir: Path,
    probes_path: Path,
    corpus_path: Path,
    device: torch.device,
    window: int = 1024,
    resident: int = 4,
    l2_tiles: int = 0,
    max_new: int = 56,
) -> dict:
    model = load(run_dir / "pages", capacity=resident, l2_tiles=l2_tiles, packed_slab=True)
    model.core.to(device)
    model.cache.device = device
    if getattr(model, "patcher", None) is not None:
        model.patcher.to(device)
    if getattr(model, "deliberation", None) is not None:
        model.deliberation.to(device)

    corpus = ByteCorpus.from_path(str(corpus_path), window, 0.02)
    bpb = dev_bits(model, corpus, device)
    data = json.loads(probes_path.read_text(encoding="utf-8"))

    summary: dict[str, dict] = {}
    samples: dict[str, list[dict]] = {}
    has_ep = getattr(model, "episodic_mem", None) is not None
    zero_summary: dict[str, dict] = {}
    for cat, items in data["categories"].items():
        correct = 0
        zero_correct = 0
        prompt_lens: list[int] = []
        ratios: list[float] = []
        cat_samples: list[dict] = []
        for idx, item in enumerate(items):
            prompt_lens.append(len(item["prompt"].encode("utf-8")))
            gen, ratio = _generate(model, item["prompt"], device, window=window, max_new=max_new, temperature=0.0, use_episodic=True)
            pred = _extract_ans(gen)
            correct += int(pred == item["expected"])
            ratios.append(ratio)
            if has_ep and cat in ("LONG-HOP2-DIST16", "LONG-HOP2-DIST24"):
                z_gen, _ = _generate(model, item["prompt"], device, window=window, max_new=max_new, temperature=0.0, use_episodic=False)
                zero_correct += int(_extract_ans(z_gen) == item["expected"])
            if idx == 0:
                nuc, _ = _generate(model, item["prompt"], device, window=window, max_new=max_new, temperature=0.8, top_p=0.9, use_episodic=True)
                cat_samples.append({
                    "prompt_bytes": len(item["prompt"].encode("utf-8")),
                    "prompt_head": item["prompt"][:80],
                    "prompt_tail": item["prompt"][-40:],
                    "expected": item["expected"],
                    "pred": pred,
                    "greedy": gen,
                    "nucleus": nuc,
                    "compression_ratio": round(ratio, 2),
                })
        total = len(items)
        summary[cat] = {
            "exact_match_pct": round(100.0 * correct / max(total, 1), 1),
            "correct": correct,
            "total": total,
            "mean_prompt_bytes": round(sum(prompt_lens) / max(len(prompt_lens), 1), 1),
            "mean_bytes_per_patch": round(sum(ratios) / max(len(ratios), 1), 2),
        }
        if has_ep and cat in ("LONG-HOP2-DIST16", "LONG-HOP2-DIST24"):
            zero_summary[cat] = {
                "exact_match_pct": round(100.0 * zero_correct / max(total, 1), 1),
                "correct": zero_correct,
                "total": total,
            }
        samples[cat] = cat_samples

    result = {
        "run_dir": str(run_dir),
        "window": window,
        "patched": getattr(model, "patcher", None) is not None,
        "episodic": has_ep,
        "dev_bpb": round(bpb, 4),
        "summary": summary,
        "zero_control": zero_summary,
        "samples": samples,
    }
    out_name = f"longctx_eval_w{window}.json"
    (run_dir / out_name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate flat or H-Net patched TiledModel on long-context hop-2 probes.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path, default=Path("work/corpora/gi-longctx-hop2-v1/longctx_probes.json"))
    p.add_argument("--corpus", type=Path, default=Path("work/corpora/gi-longctx-hop2-v1/train.txt"))
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--device", default="auto")
    p.add_argument("--resident", type=int, default=4)
    p.add_argument("--l2-tiles", type=int, default=0)
    p.add_argument("--max-new", type=int, default=56)
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(args.run_dir, args.probes, args.corpus, torch.device(hw.device), args.window, args.resident, args.l2_tiles, args.max_new)
    print(f"### Long-Context Probe Eval: `{args.run_dir.name}` (`window={res['window']}`, `patched={res['patched']}`, `dev_bpb={res['dev_bpb']:.4f}`)\n")
    print("| Category | Exact Match (%) | Correct / Total | Mean Bytes | Bytes/Patch |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for cat, st in res["summary"].items():
        print(f"| `{cat}` | {st['exact_match_pct']:.1f}% | {st['correct']}/{st['total']} | {st['mean_prompt_bytes']:.1f} | {st['mean_bytes_per_patch']:.2f} |")
    if res.get("zero_control"):
        print("\n#### ZERO Prefix-Skip Control (Causal Proof)\n")
        for cat, zst in res["zero_control"].items():
            print(f"- `{cat}` ZERO: {zst['exact_match_pct']:.1f}% ({zst['correct']}/{zst['total']})")
    print("\n#### Verbatim Samples")
    for cat, items in res["samples"].items():
        s = items[0]
        print(f"- **{cat}** (`{s['prompt_bytes']}B`, `exp={s['expected']!r}`, `pred={s['pred']!r}`, `ratio={s['compression_ratio']:.2f}`): `{s['prompt_head']} ... {s['prompt_tail']}`")
        print(f"  - greedy (T=0.0): `{s['greedy']}`")
        print(f"  - nucleus (T=0.8, p=0.9): `{s['nucleus']}`")


if __name__ == "__main__":
    main()
