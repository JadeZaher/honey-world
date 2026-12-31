"""Evaluate Arm V8-R1 on held-out Python REPO-FIM, SYNTH-FIM, BUG-FIX, and live AST-verifier retry loop."""
from __future__ import annotations

import argparse
import ast
import json
import resource
from pathlib import Path

import torch

from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.infer import generate_fast
from honey_world.tiles.train import WINDOW, dev_bits


def _strip_end(text: str) -> str:
    return text.split("\n<END>", 1)[0].split("<END>", 1)[0].rstrip("\n")


def _can_parse(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg}"


def _gen(model, prompt: str, max_new: int = 96, temperature: float = 0.0, top_p: float = 0.9) -> str:
    ids = generate_fast(
        model,
        list(prompt.encode("utf-8")[-WINDOW:]),
        max_new=max_new,
        width=WINDOW,
        temperature=temperature,
        top_p=top_p if temperature > 0.0 else 1.0,
        stop_on_newline=False,
        sticky_decode_span=8,
    )
    return _strip_end(decode(ids))


def verify_and_retry_fix(gen_fn, broken_prompt: str, max_retries: int = 2) -> tuple[str, bool, int]:
    """Run greedy fix; if `ast.parse` fails, feed the real `SyntaxError` back into the model up to `max_retries` times."""
    cand = gen_fn(broken_prompt, 0.0)
    ok, err = _can_parse(cand)
    if ok:
        return cand, True, 0
    for attempt in range(1, max_retries + 1):
        retry_prompt = f"<BUG>\n{cand}\n<ERR> {err}\n<FIX>\n"
        cand = gen_fn(retry_prompt, 0.4)
        ok, err = _can_parse(cand)
        if ok:
            return cand, True, attempt
    return cand, False, max_retries


def evaluate(run_dir: Path, probes_path: Path, corpus_path: Path, device: torch.device,
             resident: int = 4, l2_tiles: int = 0) -> dict:
    pages_dir = run_dir / "pages"
    model = load(pages_dir, capacity=resident, l2_tiles=l2_tiles, packed_slab=(pages_dir / "tiles.slab").exists())
    model.core.to(device)
    model.cache.device = device
    corpus = ByteCorpus.from_path(str(corpus_path), WINDOW, 0.02)
    bpb = round(dev_bits(model, corpus, device), 4)
    data = json.loads(probes_path.read_text(encoding="utf-8"))["categories"]

    def _gen_fn(p: str, t: float) -> str:
        return _gen(model, p, max_new=112, temperature=t, top_p=0.9)

    summary: dict[str, dict] = {}
    samples: dict[str, dict] = {}

    # 1. REPO-FIM
    rf_exact = rf_strip = rf_parse = 0
    for idx, it in enumerate(data["REPO-FIM"]):
        out = _gen(model, it["prompt"], max_new=72, temperature=0.0).split("\n", 1)[0]
        rf_exact += int(out == it["expected"])
        rf_strip += int(out.strip() == it["expected"].strip())
        ok_line, _ = _can_parse(out.strip() or "pass\n" + "x")
        if out.strip():
            ok_line, _ = _can_parse(out.strip())
            if not ok_line:
                ok_line, _ = _can_parse(out.strip() + "\n    pass")
        else:
            ok_line = False
        rf_parse += int(ok_line)
        if idx == 0:
            nuc = _gen(model, it["prompt"], max_new=72, temperature=0.8).split("\n", 1)[0]
            samples["REPO-FIM"] = {"prompt": it["prompt"][-90:], "expected": it["expected"], "greedy": out, "nucleus": nuc}
    n_rf = max(len(data["REPO-FIM"]), 1)
    summary["REPO-FIM"] = {
        "exact_pct": round(100.0 * rf_exact / n_rf, 1),
        "strip_match_pct": round(100.0 * rf_strip / n_rf, 1),
        "ast_valid_pct": round(100.0 * rf_parse / n_rf, 1),
        "correct": rf_exact, "total": len(data["REPO-FIM"]),
    }

    # 2. SYNTH-FIM
    sf_exact = sf_parse = 0
    for idx, it in enumerate(data["SYNTH-FIM"]):
        out = _gen(model, it["prompt"], max_new=64, temperature=0.0).split("\n", 1)[0]
        sf_exact += int(out.strip() == it["expected"].strip())
        spliced = "\n".join(part for part in (it["prefix"], out, it["suffix"]) if part)
        ok_fn, _ = _can_parse(spliced)
        sf_parse += int(ok_fn)
        if idx == 0:
            nuc = _gen(model, it["prompt"], max_new=64, temperature=0.8).split("\n", 1)[0]
            samples["SYNTH-FIM"] = {"prompt": it["prompt"], "expected": it["expected"], "greedy": out, "nucleus": nuc, "ast_ok": ok_fn}
    n_sf = max(len(data["SYNTH-FIM"]), 1)
    summary["SYNTH-FIM"] = {
        "exact_pct": round(100.0 * sf_exact / n_sf, 1),
        "ast_valid_pct": round(100.0 * sf_parse / n_sf, 1),
        "correct": sf_exact, "total": len(data["SYNTH-FIM"]),
    }

    # 3. BUG-FIX & BUG-FIX-VERIFY-LOOP
    bf_exact = bf_parse = vl_exact = vl_parse = 0
    retries_sum = 0
    for idx, it in enumerate(data["BUG-FIX"]):
        out = _gen(model, it["prompt"], max_new=112, temperature=0.0)
        ok_fix, _ = _can_parse(out)
        bf_exact += int(out.strip() == it["expected"].strip())
        bf_parse += int(ok_fix)
        v_out, v_ok, n_ret = verify_and_retry_fix(_gen_fn, it["prompt"], max_retries=2)
        vl_exact += int(v_out.strip() == it["expected"].strip())
        vl_parse += int(v_ok)
        retries_sum += n_ret
        if idx == 0:
            nuc = _gen(model, it["prompt"], max_new=112, temperature=0.8)
            samples["BUG-FIX"] = {
                "prompt": it["prompt"], "expected": it["expected"],
                "greedy": out, "nucleus": nuc, "ast_ok": ok_fix,
                "verify_loop_out": v_out, "verify_loop_ok": v_ok, "retries": n_ret,
            }
    n_bf = max(len(data["BUG-FIX"]), 1)
    summary["BUG-FIX"] = {
        "exact_pct": round(100.0 * bf_exact / n_bf, 1),
        "ast_valid_pct": round(100.0 * bf_parse / n_bf, 1),
        "correct": bf_exact, "total": len(data["BUG-FIX"]),
    }
    summary["BUG-FIX-VERIFY-LOOP"] = {
        "exact_pct": round(100.0 * vl_exact / n_bf, 1),
        "ast_valid_pct": round(100.0 * vl_parse / n_bf, 1),
        "mean_retries": round(retries_sum / n_bf, 2),
        "correct": vl_parse, "total": len(data["BUG-FIX"]),
    }

    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    result = {
        "run_dir": str(run_dir),
        "dev_bpb": bpb,
        "peak_rss_mib": peak_rss_mib,
        "summary": summary,
        "samples": samples,
    }
    (run_dir / "py_fim_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Arm V8-R1 on Python FIM + AST-verifier loop.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path, default=Path("work/corpora/py-fim-ast-v1/fim_probes.json"))
    p.add_argument("--corpus", type=Path, default=Path("work/corpora/py-fim-ast-v1/train.txt"))
    p.add_argument("--resident", type=int, default=4)
    p.add_argument("--l2-tiles", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(args.run_dir, args.probes, args.corpus, torch.device(hw.device), args.resident, args.l2_tiles)
    print(f"### Arm V8-R1 Python FIM + AST-Verifier Eval: `{args.run_dir.name}` (`dev_bpb={res['dev_bpb']:.4f}`, `peak_rss={res['peak_rss_mib']:.1f} MiB`)\n")
    print("| Category | Exact Line/Fix (%) | AST-Valid (%) | Extra |")
    print("| :--- | ---: | ---: | :--- |")
    for cat, st in res["summary"].items():
        extra = f"strip={st['strip_match_pct']:.1f}%" if "strip_match_pct" in st else (f"retries={st['mean_retries']:.2f}" if "mean_retries" in st else "")
        print(f"| `{cat}` | {st['exact_pct']:.1f}% | {st['ast_valid_pct']:.1f}% | {extra} |")
    print("\n#### Verbatim Samples")
    for cat, s in res["samples"].items():
        print(f"- **`{cat}`** (`exp={s['expected']!r}`):")
        print(f"  - greedy (T=0.0): `{s['greedy']!r}`")
        print(f"  - nucleus (T=0.8, p=0.9): `{s['nucleus']!r}`")


if __name__ == "__main__":
    main()
