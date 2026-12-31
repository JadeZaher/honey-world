"""Unified 4-pillar evaluation for V9 Ouro + Titans-MAC + PKM checkpoints (always via hierarchical_predict)."""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.hierarchy import hierarchical_predict
from honey_world.tiles.infer import commit_window_fast_state
from honey_world.tiles.train import WINDOW, dev_bits

ANS_RE = re.compile(r"ANS:\s*([A-Za-z0-9_-]+)")
CALC_CALL_RE = re.compile(r"\[calc:(\d+)\s*([+-])\s*(\d+)\s*=>")


def _extract_ans(text: str) -> str:
    m = ANS_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip().split()[0] if text.strip() else ""


def _can_parse(code: str, allow_line_frag: bool = False) -> bool:
    s = code.strip() if allow_line_frag else code
    if not s.strip():
        return False
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        if allow_line_frag:
            try:
                ast.parse(s + "\n    pass")
                return True
            except SyntaxError:
                return False
        return False


@torch.no_grad()
def _generate_ouro(
    model,
    prompt: str,
    device: torch.device,
    max_new: int = 80,
    temperature: float = 0.0,
    top_p: float = 0.9,
    stop_nl: bool = True,
    tool_calc: bool = False,
    reset_mem: bool = True,
    seed: int = 7,
) -> tuple[str, float]:
    if reset_mem:
        model.reset_fast_state(1)
    seq = list(prompt.encode("utf-8"))
    start_len = len(seq)
    gen = torch.Generator(device=device).manual_seed(seed)
    steps_log: list[int] = []
    halt_mode = "ouro" if (getattr(model, "deliberation", None) is not None and model.deliberation.cfg.ouro_mode) else None
    emitted = ""
    while len(seq) - start_len < max_new:
        x = torch.tensor([seq[-WINDOW:]], dtype=torch.long, device=device)
        logits, st = hierarchical_predict(model, x, halt_mode=halt_mode)
        steps_log.append(st)
        row = logits[0, -1]
        if temperature > 0.0:
            probs = torch.softmax(row / temperature, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cdf = sp.cumsum(dim=-1)
            sp = sp * ((cdf - sp) <= top_p)
            sp = sp / sp.sum().clamp_min(1e-12)
            nxt = int(si[torch.multinomial(sp, 1, generator=gen)].item())
        else:
            nxt = int(row.argmax().item())
        seq.append(nxt)
        if stop_nl and nxt == 0x0A:
            break
        emitted = decode(seq[start_len:])
        if tool_calc and emitted.endswith("=>"):
            m = CALC_CALL_RE.search(emitted)
            if m:
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                val = (a + b) if op == "+" else (a - b)
                inject = f"{val}]".encode("utf-8")
                seq.extend(inject)
                emitted = decode(seq[start_len:])
        if not stop_nl and "<END>" in emitted:
            break
    out = decode(seq[start_len:])
    if stop_nl:
        out = out.split("\n", 1)[0]
    else:
        out = out.split("\n<END>", 1)[0].split("<END>", 1)[0].rstrip("\n")
    return out, float(sum(steps_log) / max(len(steps_log), 1))


@torch.no_grad()
def _score_span_bpb(model, prompt: str, gold: str, device: torch.device) -> float:
    full = prompt + (" " if not prompt.endswith((" ", "\n")) else "") + gold
    p_len = len(prompt.encode("utf-8"))
    toks = list(full.encode("utf-8"))[:WINDOW]
    if len(toks) <= p_len:
        return 0.0
    x = torch.tensor([toks], dtype=torch.long, device=device)
    halt_mode = "ouro" if (getattr(model, "deliberation", None) is not None and model.deliberation.cfg.ouro_mode) else None
    logits, _ = hierarchical_predict(model, x, halt_mode=halt_mode)
    t_start = max(0, p_len - 1)
    ce = F.cross_entropy(logits[0, t_start:-1], x[0, t_start + 1 :], reduction="mean").item()
    return float(ce / math.log(2.0))


def evaluate(run_dir: Path, device: torch.device, resident: int = 4, l2_tiles: int = 4,
             n_per_cat: int = 12, corpora_root: Path = Path("work/corpora")) -> dict:
    model = load(run_dir / "pages", capacity=resident, l2_tiles=l2_tiles, packed_slab=True)
    model.core.to(device)
    model.cache.device = device
    if getattr(model, "deliberation", None) is not None:
        model.deliberation.to(device)
    if getattr(model, "episodic_mem", None) is not None:
        model.episodic_mem.to(device)

    u_corpus = ByteCorpus.from_path(str(corpora_root / "gi-unified-v9/train.txt"), WINDOW, 0.02)
    bpb = round(dev_bits(model, u_corpus, device), 4)
    results: dict = {"run_dir": str(run_dir), "dev_bpb": bpb, "n_per_cat": n_per_cat, "pillars": {}, "samples": {}}

    # Pillar 1: varhop
    vh_data = json.loads((corpora_root / "gi-varhop-openvocab-v1/varhop_probes.json").read_text())["categories"]
    p1: dict = {}
    for cat in ("HOP2", "HOP4-FWD", "HOP4-REV", "BRK-ABSENT", "HOP5-ZEROSHOT"):
        items = vh_data[cat][:n_per_cat]
        ok = 0
        ds = []
        for idx, it in enumerate(items):
            g, d = _generate_ouro(model, it["prompt"], device, max_new=88, temperature=0.0)
            ok += int(_extract_ans(g) == it["expected"])
            ds.append(d)
            if idx == 0:
                n, dn = _generate_ouro(model, it["prompt"], device, max_new=88, temperature=0.8, seed=13)
                results["samples"][f"P1:{cat}"] = {"exp": it["expected"], "greedy": g, "nucleus": n, "d": round(d, 2), "dn": round(dn, 2)}
        p1[cat] = {"em_pct": round(100.0 * ok / max(len(items), 1), 1), "correct": ok, "total": len(items), "mean_depth": round(sum(ds) / max(len(ds), 1), 2)}
    results["pillars"]["varhop"] = p1

    # Pillar 2: circuits (ARITH-TOOL, BROKEN-UNKNOWN, STORY)
    ci_data = json.loads((corpora_root / "gi-circuits-v1/probes.json").read_text())["categories"]
    p2: dict = {}
    for cat in ("ARITH", "BROKEN-UNKNOWN"):
        items = ci_data[cat][:n_per_cat]
        ok = 0
        for idx, it in enumerate(items):
            g, d = _generate_ouro(model, it["prompt"], device, max_new=72, temperature=0.0, tool_calc=(cat == "ARITH"))
            pred = _extract_ans(g)
            ok += int(pred == str(it["expected"]))
            if idx == 0:
                n, _ = _generate_ouro(model, it["prompt"], device, max_new=72, temperature=0.8, tool_calc=(cat == "ARITH"), seed=17)
                results["samples"][f"P2:{cat}"] = {"exp": str(it["expected"]), "greedy": g, "nucleus": n, "d": round(d, 2)}
        lbl = "ARITH-TOOL" if cat == "ARITH" else cat
        p2[lbl] = {"em_pct": round(100.0 * ok / max(len(items), 1), 1), "correct": ok, "total": len(items)}
    st_it = ci_data["STORY"][0]
    sg, sd = _generate_ouro(model, st_it["prompt"], device, max_new=96, temperature=0.0)
    sn, _ = _generate_ouro(model, st_it["prompt"], device, max_new=96, temperature=0.8, seed=19)
    results["samples"]["P2:STORY"] = {"prompt": st_it["prompt"], "greedy": sg, "nucleus": sn, "d": round(sd, 2)}
    results["pillars"]["circuits"] = p2

    # Pillar 3: Python FIM + BUG-FIX
    fi_data = json.loads((corpora_root / "py-fim-ast-v1/fim_probes.json").read_text())["categories"]
    p3: dict = {}
    for cat in ("SYNTH-FIM", "BUG-FIX"):
        items = fi_data[cat][:n_per_cat]
        ex = ast_ok = 0
        stop_nl = cat != "BUG-FIX"
        for idx, it in enumerate(items):
            g, d = _generate_ouro(model, it["prompt"], device, max_new=96, temperature=0.0, stop_nl=stop_nl)
            ex += int(g == it["expected"])
            ast_ok += int(_can_parse(g, allow_line_frag=stop_nl))
            if idx == 0:
                n, _ = _generate_ouro(model, it["prompt"], device, max_new=96, temperature=0.8, stop_nl=stop_nl, seed=23)
                results["samples"][f"P3:{cat}"] = {"exp": it["expected"], "greedy": g, "nucleus": n, "d": round(d, 2)}
        p3[cat] = {
            "exact_pct": round(100.0 * ex / max(len(items), 1), 1),
            "ast_pct": round(100.0 * ast_ok / max(len(items), 1), 1),
            "exact": ex, "ast": ast_ok, "total": len(items),
        }
    results["pillars"]["py_fim_ast"] = p3

    # Pillar 4: cross-window (WARM vs ZERO)
    xw_data = json.loads((corpora_root / "gi-xwin-hop2-v1/xwin_probes.json").read_text())["categories"]
    p4: dict = {}
    for cat in ("XWIN-FWD", "XWIN-REV", "XWIN-BRK"):
        items = xw_data[cat][:n_per_cat]
        w_ok = z_ok = 0
        w_bpbs, z_bpbs = [], []
        for idx, it in enumerate(items):
            w1 = torch.tensor([list(it["win1"].encode("utf-8"))[:WINDOW]], dtype=torch.long, device=device)
            model.reset_fast_state(1)
            commit_window_fast_state(model, w1, commit_from=0)
            wb = _score_span_bpb(model, it["prompt"], it["gold"], device)
            wg, wd = _generate_ouro(model, it["prompt"], device, max_new=44, temperature=0.0, reset_mem=False)
            w_bpbs.append(wb)
            w_ok += int(_extract_ans(wg) == it["expected"])

            model.reset_fast_state(1)
            zb = _score_span_bpb(model, it["prompt"], it["gold"], device)
            zg, _ = _generate_ouro(model, it["prompt"], device, max_new=44, temperature=0.0, reset_mem=False)
            z_bpbs.append(zb)
            z_ok += int(_extract_ans(zg) == it["expected"])
            if idx == 0:
                results["samples"][f"P4:{cat}"] = {"exp": it["expected"], "warm_greedy": wg, "zero_greedy": zg, "warm_bpb": round(wb, 3), "zero_bpb": round(zb, 3), "d": round(wd, 2)}
        p4[cat] = {
            "warm_em_pct": round(100.0 * w_ok / max(len(items), 1), 1),
            "zero_em_pct": round(100.0 * z_ok / max(len(items), 1), 1),
            "warm_bpb": round(sum(w_bpbs) / max(len(w_bpbs), 1), 3),
            "zero_bpb": round(sum(z_bpbs) / max(len(z_bpbs), 1), 3),
        }
    results["pillars"]["xwin"] = p4

    (run_dir / "v9_unified_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate unified V9 Ouro + Titans-MAC + PKM checkpoint across 4 pillars.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--resident", type=int, default=4)
    p.add_argument("--l2-tiles", type=int, default=4)
    p.add_argument("--n-per-cat", type=int, default=12)
    args = p.parse_args()
    hw = detect_hardware(preferred_device=args.device)
    res = evaluate(args.run_dir, torch.device(hw.device), args.resident, args.l2_tiles, args.n_per_cat)
    print(f"### V9 Unified 4-Pillar Eval: `{args.run_dir.name}` (`dev_bpb={res['dev_bpb']:.4f}`, `N={res['n_per_cat']}`/cat)\n")
    print(json.dumps(res["pillars"], indent=2))
    print("\n#### Verbatim Samples")
    for k, s in res["samples"].items():
        print(f"- **{k}**: `{s}`")


if __name__ == "__main__":
    main()
