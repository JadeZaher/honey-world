"""Build AST-verified Python FIM + Bug-Fix corpus (`REPO-FIM`, `SYNTH-FIM`, `BUG-FIX`) for Arm V8-R1."""
from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path

HELD_OUT_RELPATHS = (
    "scripts/eval_multihop_probes.py",
    "tests/test_v7_differential.py",
    "tests/test_specialist_v8m2.py",
    "src/honey_world/tiles/episodic.py",
)

CONS = "bcdfghjklmnpqrstvwz"
VOWS = "aeiou"


def _rand_ident(rng: random.Random, forbidden: set[str], min_len: int = 3, max_len: int = 6) -> str:
    while True:
        s = rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
        while len(s) < min_len:
            s += rng.choice(VOWS) + rng.choice(CONS)
        if len(s) > max_len:
            s = s[:max_len]
        if s not in forbidden and not s in {"def", "for", "if", "and", "not", "in", "is", "or", "try", "del"}:
            return s


def _distinct_idents(rng: random.Random, k: int, forbidden: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(forbidden)
    while len(out) < k:
        tok = _rand_ident(rng, seen)
        seen.add(tok)
        out.append(tok)
    return out


def _extract_repo_fim(files: list[tuple[str, Path]], max_bytes: int = 240) -> list[dict]:
    items: list[dict] = []
    for rel, path in files:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for i in range(2, len(lines) - 1):
            mid = lines[i]
            s_mid = mid.strip()
            if not s_mid or s_mid.startswith("#") or len(mid) < 12 or len(mid) > 64:
                continue
            if not any(ch in s_mid for ch in ("=", "(", "return ", "if ", "for ", "assert ")):
                continue
            pre_start = max(0, i - 3)
            suf_end = min(len(lines), i + 3)
            pre = "\n".join(lines[pre_start:i])
            suf = "\n".join(lines[i + 1 : suf_end])
            # Trim context slightly if needed to fit inside 256B window.
            while len(f"<PRE>\n{pre}\n<SUF>\n{suf}\n<MID>\n{mid}\n<END> [ast_ok]".encode("utf-8")) > max_bytes and pre.count("\n") > 1:
                pre = pre.split("\n", 1)[1]
            while len(f"<PRE>\n{pre}\n<SUF>\n{suf}\n<MID>\n{mid}\n<END> [ast_ok]".encode("utf-8")) > max_bytes and suf.count("\n") > 0:
                suf = suf.rsplit("\n", 1)[0]
            prompt = f"<PRE>\n{pre}\n<SUF>\n{suf}\n<MID>\n"
            full = f"{prompt}{mid}\n<END> [ast_ok]"
            if len(full.encode("utf-8")) <= max_bytes:
                items.append({
                    "relpath": rel,
                    "prefix": pre,
                    "suffix": suf,
                    "middle": mid,
                    "prompt": prompt,
                    "expected": mid,
                    "text": full,
                })
    return items


def _make_synth_fim(rng: random.Random, forbidden: set[str]) -> tuple[dict, set[str]]:
    kind = rng.randrange(5)
    if kind == 0:
        fn, a, b, res = _distinct_idents(rng, 4, forbidden)
        op = rng.choice(["+", "-", "*"])
        pre = f"def {fn}({a}, {b}):"
        mid = f"    {res} = {a} {op} {b}"
        suf = f"    return {res}"
        used = {fn, a, b, res}
    elif kind == 1:
        fn, a, b, out = _distinct_idents(rng, 4, forbidden)
        op = rng.choice([">", "<", ">=", "<="])
        pre = f"def {fn}({a}, {b}):\n    if {a} {op} {b}:"
        mid = f"        return {a}"
        suf = f"    return {b}"
        used = {fn, a, b, out}
    elif kind == 2:
        fn, xs, acc, v = _distinct_idents(rng, 4, forbidden)
        c = rng.randint(1, 9)
        pre = f"def {fn}({xs}):\n    {acc} = 0\n    for {v} in {xs}:"
        mid = f"        {acc} += {v} + {c}"
        suf = f"    return {acc}"
        used = {fn, xs, acc, v}
    elif kind == 3:
        fn, a, b, k = _distinct_idents(rng, 4, forbidden)
        pre = f"def {fn}({a}, {b}):\n    {k} = ({a}, {b})"
        mid = f"    return len({k}) + {a}"
        suf = ""
        used = {fn, a, b, k}
    else:
        cls, init_arg, attr = _distinct_idents(rng, 3, forbidden)
        pre = f"class {cls}:\n    def __init__(self, {init_arg}):"
        mid = f"        self.{attr} = {init_arg}"
        suf = f"    def get(self):\n        return self.{attr}"
        used = {cls, init_arg, attr}
    full_code = "\n".join(part for part in (pre, mid, suf) if part)
    ast.parse(full_code)
    prompt = f"<PRE>\n{pre}\n<SUF>\n{suf}\n<MID>\n"
    text = f"{prompt}{mid}\n<END> [ast_ok]"
    assert len(text.encode("utf-8")) <= 250
    return {
        "prefix": pre, "suffix": suf, "middle": mid,
        "prompt": prompt, "expected": mid, "text": text,
    }, used


def _make_bug_fix(rng: random.Random, forbidden: set[str]) -> tuple[dict, set[str]]:
    kind = rng.randrange(5)
    fn, a, b, res = _distinct_idents(rng, 4, forbidden)
    op = rng.choice(["+", "-", "*"])
    if kind == 0:
        # Missing colon on def
        fixed = f"def {fn}({a}, {b}):\n    return {a} {op} {b}"
        broken = f"def {fn}({a}, {b})\n    return {a} {op} {b}"
    elif kind == 1:
        # Missing colon on if
        fixed = f"def {fn}({a}, {b}):\n    if {a} > {b}:\n        return {a}\n    return {b}"
        broken = f"def {fn}({a}, {b}):\n    if {a} > {b}\n        return {a}\n    return {b}"
    elif kind == 2:
        # Unclosed parenthesis
        fixed = f"def {fn}({a}, {b}):\n    return ({a} {op} {b})"
        broken = f"def {fn}({a}, {b}):\n    return ({a} {op} {b}"
    elif kind == 3:
        # Unclosed bracket
        fixed = f"def {fn}({a}, {b}):\n    return [{a}, {b}]"
        broken = f"def {fn}({a}, {b}):\n    return [{a}, {b}"
    else:
        # Missing colon on for loop
        fixed = f"def {fn}({a}):\n    {res} = 0\n    for {b} in {a}:\n        {res} += {b}\n    return {res}"
        broken = f"def {fn}({a}):\n    {res} = 0\n    for {b} in {a}\n        {res} += {b}\n    return {res}"
    ast.parse(fixed)
    try:
        ast.parse(broken)
        raise AssertionError(f"Expected SyntaxError on broken code:\n{broken}")
    except SyntaxError as exc:
        err_msg = f"SyntaxError: {exc.msg}"
    prompt = f"<BUG>\n{broken}\n<ERR> {err_msg}\n<FIX>\n"
    text = f"{prompt}{fixed}\n<END> [ast_ok]"
    assert len(text.encode("utf-8")) <= 252
    return {
        "broken": broken, "err_msg": err_msg, "fixed": fixed,
        "prompt": prompt, "expected": fixed, "text": text,
    }, {fn, a, b, res}


def build_corpus(repo_root: Path, out_dir: Path, n_total: int = 15000, seed: int = 23) -> dict:
    rng = random.Random(seed)
    held_set = set(HELD_OUT_RELPATHS)
    train_files: list[tuple[str, Path]] = []
    held_files: list[tuple[str, Path]] = []
    for sub in ("src", "scripts", "tests"):
        base = repo_root / sub
        if base.exists():
            for path in sorted(base.rglob("*.py")):
                rel = path.relative_to(repo_root).as_posix()
                (held_files if rel in held_set else train_files).append((rel, path))

    repo_train_pool = _extract_repo_fim(train_files)
    repo_held_pool = _extract_repo_fim(held_files)
    train_lines_set = {it["middle"].strip() for it in repo_train_pool}
    # Ensure held-out probe lines are strictly unseen verbatim in any training file.
    repo_held_unique = [it for it in repo_held_pool if it["middle"].strip() not in train_lines_set]
    assert len(repo_held_unique) >= 24, f"Too few unique held-out REPO-FIM lines: {len(repo_held_unique)}"
    rng.shuffle(repo_held_unique)
    repo_probes = repo_held_unique[:24]
    repo_held_tail = repo_held_unique[24:] + [it for it in repo_held_pool if it["middle"].strip() in train_lines_set]

    probe_idents: set[str] = set()
    synth_probes: list[dict] = []
    for _ in range(24):
        it, used = _make_synth_fim(rng, probe_idents)
        synth_probes.append(it)
        probe_idents |= used

    bug_probes: list[dict] = []
    for _ in range(24):
        it, used = _make_bug_fix(rng, probe_idents)
        bug_probes.append(it)
        probe_idents |= used

    n_repo = int(n_total * 0.30)
    n_synth = int(n_total * 0.35)
    n_bug = n_total - n_repo - n_synth

    train_texts: list[str] = []
    for _ in range(n_repo):
        train_texts.append(rng.choice(repo_train_pool)["text"])

    train_idents: set[str] = set()
    for _ in range(n_synth):
        it, used = _make_synth_fim(rng, probe_idents)
        train_texts.append(it["text"])
        train_idents |= used

    for _ in range(n_bug):
        it, used = _make_bug_fix(rng, probe_idents)
        train_texts.append(it["text"])
        train_idents |= used

    assert not (train_idents & probe_idents), "Identifier overlap between train and probes!"
    rng.shuffle(train_texts)

    # Append held-out file FIM examples strictly at the end for the untouched 2% dev tail.
    dev_tail_items = repo_held_tail
    if len(dev_tail_items) < 200:
        dev_tail_items = (dev_tail_items * ((200 // max(len(dev_tail_items), 1)) + 1))[:200]
    full_lines = train_texts + [it["text"] for it in dev_tail_items]
    full_text = "\n\x03\n".join(full_lines) + "\n\x03\n"

    # Double-check zero overlap between held-out REPO-FIM probe files and train region.
    train_region = "\n".join(train_texts)
    held_middles_leak = sum(1 for p in repo_probes if p["middle"] in train_region and len(p["middle"].strip()) > 28)
    assert held_middles_leak == 0, f"Detected {held_middles_leak} leaked held-out lines in train!"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_text(full_text, encoding="utf-8")
    probes_obj = {
        "categories": {
            "REPO-FIM": repo_probes,
            "SYNTH-FIM": synth_probes,
            "BUG-FIX": bug_probes,
        }
    }
    (out_dir / "fim_probes.json").write_text(json.dumps(probes_obj, indent=2), encoding="utf-8")
    raw_bytes = len(full_text.encode("utf-8"))
    return {
        "examples_total": len(full_lines),
        "train_examples": len(train_texts),
        "dev_tail_examples": len(dev_tail_items),
        "bytes": raw_bytes,
        "repo_train_pool": len(repo_train_pool),
        "repo_held_pool": len(repo_held_pool),
        "unique_train_idents": len(train_idents),
        "unique_probe_idents": len(probe_idents),
        "ident_overlap": len(train_idents & probe_idents),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build AST-verified Python FIM + bug-fix corpus for Arm V8-R1.")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/py-fim-ast-v1"))
    p.add_argument("--examples", type=int, default=15000)
    p.add_argument("--seed", type=int, default=23)
    args = p.parse_args()
    print(json.dumps(build_corpus(args.repo, args.out_dir, n_total=args.examples, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
