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
from honey_world.tiles.infer import generate_fast
from honey_world.tiles.train import WINDOW, dev_bits

ANS_RE = re.compile(r"ANS:\s*([A-Za-z0-9_-]+)")
CALC_CALL_RE = re.compile(r"\[calc:(\d+)\s*([+-])\s*(\d+)\s*=>")


def _generate_tool_calc(model, prompt: str, max_new: int, device: torch.device,
                        temperature: float = 0.0, top_p: float = 0.9, sticky_span: int = 8,
                        max_calls: int = 3) -> str:
    """Decode causally while intercepting `[calc:A±B=>` to inject deterministic calculator outputs."""
    cur = ""
    for _ in range(max_calls + 1):
        rem = max_new - len(cur)
        if rem <= 0:
            break
        chunk = _generate(model, prompt + cur, rem, device, temperature=temperature, top_p=top_p, sticky_span=sticky_span)
        m = CALC_CALL_RE.search(chunk)
        if m is None:
            cur += chunk
            break
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        val = a + b if op == "+" else a - b
        cur += chunk[: m.end()] + f"{val}]"
        if "\n" in chunk[: m.end()]:
            break
    return cur


def _generate(model, prompt: str, max_new: int, device: torch.device,
              temperature: float = 0.0, top_p: float = 0.9, sticky_span: int = 8) -> str:
    p_bytes = list(prompt.encode("utf-8"))
    if getattr(model, "patcher", None) is not None or getattr(model, "deliberation", None) is not None:
        from honey_world.tiles.hierarchy import hierarchical_predict
        seq = list(p_bytes)
        with torch.no_grad():
            for _ in range(max_new):
                x = torch.tensor([seq[-WINDOW:]], dtype=torch.long, device=device)
                logits, _ = hierarchical_predict(model, x)
                nxt = int(logits[0, -1].argmax().item())
                seq.append(nxt)
                if nxt == 10 and len(seq) > len(p_bytes) + 4:
                    break
        return decode(seq[len(p_bytes) :])
    out = generate_fast(
        model,
        p_bytes,
        max_new=max_new,
        width=WINDOW,
        temperature=temperature,
        top_p=top_p if temperature > 0.0 else 1.0,
        stop_on_newline=True,
        sticky_decode_span=sticky_span,
    )
    return decode(out)


def _extract_ans(gen: str) -> str:
    m = ANS_RE.search(gen)
    return m.group(1) if m else ""


def evaluate(run_dir: Path, probes_path: Path, corpus_path: Path, device: torch.device,
             max_new: int = 48, temperature: float = 0.0, top_p: float = 0.9,
             resident: int = 64, l2_tiles: int = 64, tool_calc: bool = False,
             mount_pack: Path | None = None) -> dict:
    pages_dir = run_dir / "pages"
    model = load(pages_dir, capacity=resident, l2_tiles=l2_tiles, packed_slab=(pages_dir / "tiles.slab").exists())
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)
    if mount_pack is not None:
        from honey_world.tiles.specialist import mount_specialist_pack
        mount_specialist_pack(model, mount_pack, freeze_base=True)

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
                entry = {
                    "prompt": item["prompt"], "expected": exp, "pred": pred,
                    "ok": ok, "self_loop": is_loop, "generated": gen.strip(),
                }
                if temperature == 0.0 and idx == 0:
                    nuc_gen = _generate(model, item["prompt"], max_new, device, temperature=0.8, top_p=0.9)
                    entry["nucleus_generated"] = nuc_gen.strip()
                cat_samples.append(entry)
        summary[cat] = {
            "exact_match_pct": round(100.0 * correct / max(total, 1), 1),
            "self_loop_pct": round(100.0 * self_loops / max(total, 1), 1),
            "correct": correct,
            "total": total,
        }
        samples[cat] = cat_samples

    if tool_calc and "ARITH" in probes["categories"]:
        items = probes["categories"]["ARITH"]
        correct, total = 0, len(items)
        t_samples: list[dict] = []
        for idx, item in enumerate(items):
            gen = _generate_tool_calc(model, item["prompt"], max_new, device, temperature=temperature, top_p=top_p)
            pred = _extract_ans(gen)
            exp = item.get("expected", "")
            ok = (pred == exp) if exp else bool(gen.strip())
            correct += int(ok)
            if idx < 2:
                entry = {
                    "prompt": item["prompt"], "expected": exp, "pred": pred,
                    "ok": ok, "self_loop": False, "generated": gen.strip(),
                }
                if temperature == 0.0 and idx == 0:
                    nuc_gen = _generate_tool_calc(model, item["prompt"], max_new, device, temperature=0.8, top_p=0.9)
                    entry["nucleus_generated"] = nuc_gen.strip()
                t_samples.append(entry)
        summary["ARITH-TOOL"] = {
            "exact_match_pct": round(100.0 * correct / max(total, 1), 1),
            "self_loop_pct": 0.0,
            "correct": correct,
            "total": total,
        }
        samples["ARITH-TOOL"] = t_samples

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
    p.add_argument("--resident", type=int, default=64)
    p.add_argument("--l2-tiles", type=int, default=64)
    p.add_argument("--tool-calc", action="store_true", help="Also evaluate ARITH prompts with deterministic [calc:A±B=> execution.")
    p.add_argument("--mount-pack", type=Path, default=None, help="Optionally mount a Specialist Tile Pack (freeze_base=True).")
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(
        args.run_dir, args.probes, args.corpus, torch.device(hw.device),
        max_new=args.max_new, temperature=args.temperature, top_p=args.top_p,
        resident=args.resident, l2_tiles=args.l2_tiles, tool_calc=args.tool_calc,
        mount_pack=args.mount_pack,
    )
    print(f"### Ground-Up Probe Eval: `{args.run_dir.name}` (`dev_bpb={res['dev_bpb']:.4f}`)\n")
    print("| Category | Exact Match (%) | Self-Loop Hop-1 (%) | Correct / Total |")
    print("| :--- | ---: | ---: | ---: |")
    for cat, stats in res["summary"].items():
        print(f"| `{cat}` | {stats['exact_match_pct']:.1f}% | {stats['self_loop_pct']:.1f}% | {stats['correct']}/{stats['total']} |")
    print("\n#### Verbatim Samples")
    for cat, items in res["samples"].items():
        s = items[0]
        if res["temperature"] == 0.0 and "nucleus_generated" in s:
            print(f"- **{cat}** (`exp={s['expected']!r}`, `pred={s['pred']!r}`): `{s['prompt']}`")
            print(f"  - greedy (T=0.0): `{s['generated']}`")
            print(f"  - nucleus (T=0.8, p=0.9): `{s['nucleus_generated']}`")
        else:
            print(f"- **{cat}** (`exp={s['expected']!r}`, `pred={s['pred']!r}`): `{s['prompt']}` -> `{s['generated']}`")


if __name__ == "__main__":
    main()
