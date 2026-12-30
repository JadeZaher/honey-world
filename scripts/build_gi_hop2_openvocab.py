"""Build an open-vocabulary 4-view hop-2 deduction corpus with zero overlap vs gi-circuits-v1 probes."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

CONS = "bcdfghjklmnpqrstvwxz"
VOWS = "aeiou"
ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
DIGITS = "0123456789"
SYM_RE = re.compile(r"[A-Za-z0-9]+")


def _extract_forbidden(probes_path: Path) -> set[str]:
    data = json.loads(probes_path.read_text(encoding="utf-8"))
    bad: set[str] = {"UNKNOWN", "NONE", "Facts", "Q", "A", "ANS"}
    for items in data["categories"].values():
        for item in items:
            if item.get("expected"):
                bad.add(item["expected"])
            if item.get("hop1"):
                bad.add(item["hop1"])
            for m in SYM_RE.findall(item.get("prompt", "")):
                bad.add(m)
    return bad


def _sample_symbol(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.35:
        # Pronounceable CVC / CVCC (3-4 chars)
        s = rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
        return s + rng.choice(CONS) if rng.random() < 0.5 else s
    if kind < 0.70:
        # Pronounceable CVCVC / CVCVCC (5-7 chars)
        s = (
            rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
            + rng.choice(VOWS) + rng.choice(CONS)
        )
        if rng.random() < 0.35:
            s += rng.choice(VOWS) + rng.choice(CONS)
        return s
    if kind < 0.88:
        # Short alphanumeric tag (3-5 chars, e.g. x6n, k3d, a9f2)
        ln = rng.randint(3, 5)
        chars = [rng.choice(ALNUM) for _ in range(ln)]
        chars[rng.randrange(ln)] = rng.choice(DIGITS)
        chars[0] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return "".join(chars)
    # Word-like stem + trailing digit (5-7 chars, e.g. dorak2)
    stem = rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
    return stem + rng.choice(DIGITS)


def _distinct_symbols(rng: random.Random, k: int, forbidden: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(forbidden)
    while len(out) < k:
        sym = _sample_symbol(rng)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def build_corpus(out_path: Path, probes_path: Path, n_lines: int = 32780, seed: int = 7) -> dict:
    rng = random.Random(seed)
    forbidden = _extract_forbidden(probes_path)
    unique_syms: set[str] = set()
    lines: list[str] = []

    for i in range(n_lines):
        view = i % 4
        if view == 0:
            a, b, c = _distinct_symbols(rng, 3, forbidden)
            unique_syms.update((a, b, c))
            lines.append(f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
        elif view == 1:
            a, b, c = _distinct_symbols(rng, 3, forbidden)
            unique_syms.update((a, b, c))
            lines.append(f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
        elif view == 2:
            a, b, c, d1, d2, d3, d4 = _distinct_symbols(rng, 7, forbidden)
            unique_syms.update((a, b, c, d1, d2, d3, d4))
            facts = [f"{a}->{b}", f"{d1}->{d2}", f"{b}->{c}", f"{d3}->{d4}"]
            rng.shuffle(facts)
            lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
        else:
            a, b, c, d = _distinct_symbols(rng, 4, forbidden)
            unique_syms.update((a, b, c, d))
            lines.append(f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A: {a}->{b}->NONE. ANS: UNKNOWN")

    rng.shuffle(lines)
    overlap = unique_syms & forbidden
    assert not overlap, f"Forbidden symbol overlap detected: {overlap}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return {"lines": len(lines), "bytes": len(text.encode("utf-8")), "unique_symbols": len(unique_syms), "overlap": len(overlap)}


def main() -> None:
    p = argparse.ArgumentParser(description="Build open-vocabulary 4-view hop-2 corpus.")
    p.add_argument("--out", type=Path, default=Path("work/corpora/gi-hop2-openvocab-v1/train.txt"))
    p.add_argument("--probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--lines", type=int, default=32780)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    stats = build_corpus(args.out, args.probes, n_lines=args.lines, seed=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
