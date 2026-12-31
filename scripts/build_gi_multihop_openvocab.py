"""Build open-vocabulary 2-hop + 3-hop deduction corpus with strictly unseen HOP4-ZEROSHOT probes."""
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
    bad: set[str] = {"UNKNOWN", "NONE", "Facts", "Q", "A", "ANS"}
    if probes_path.exists():
        data = json.loads(probes_path.read_text(encoding="utf-8"))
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
        s = rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
        return s + rng.choice(CONS) if rng.random() < 0.5 else s
    if kind < 0.70:
        s = (
            rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
            + rng.choice(VOWS) + rng.choice(CONS)
        )
        if rng.random() < 0.35:
            s += rng.choice(VOWS) + rng.choice(CONS)
        return s
    if kind < 0.88:
        ln = rng.randint(3, 5)
        chars = [rng.choice(ALNUM) for _ in range(ln)]
        chars[rng.randrange(ln)] = rng.choice(DIGITS)
        chars[0] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return "".join(chars)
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


def _build_probes(rng: random.Random, forbidden: set[str], per_cat: int = 24) -> tuple[dict, set[str]]:
    cats: dict[str, list[dict]] = {
        "HOP2-FWD": [],
        "HOP2-REV": [],
        "HOP3-FWD": [],
        "HOP3-REV": [],
        "HOP3-DIST": [],
        "HOP3-BRK": [],
        "HOP4-ZEROSHOT": [],
    }
    probe_syms: set[str] = set()
    used = set(forbidden)

    for _ in range(per_cat):
        a, b, c = _distinct_symbols(rng, 3, used)
        used.update((a, b, c)); probe_syms.update((a, b, c))
        cats["HOP2-FWD"].append({"prompt": f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A:", "expected": c, "hops": 2, "trace": f"{a}->{b}->{c}. ANS: {c}"})

        a, b, c = _distinct_symbols(rng, 3, used)
        used.update((a, b, c)); probe_syms.update((a, b, c))
        cats["HOP2-REV"].append({"prompt": f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A:", "expected": c, "hops": 2, "trace": f"{a}->{b}->{c}. ANS: {c}"})

        a, b, c, d = _distinct_symbols(rng, 4, used)
        used.update((a, b, c, d)); probe_syms.update((a, b, c, d))
        cats["HOP3-FWD"].append({"prompt": f"Facts: {a}->{b}. {b}->{c}. {c}->{d}. Q: {a}? A:", "expected": d, "hops": 3, "trace": f"{a}->{b}->{c}->{d}. ANS: {d}"})

        a, b, c, d = _distinct_symbols(rng, 4, used)
        used.update((a, b, c, d)); probe_syms.update((a, b, c, d))
        facts = [f"{c}->{d}", f"{a}->{b}", f"{b}->{c}"]
        rng.shuffle(facts)
        cats["HOP3-REV"].append({"prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:", "expected": d, "hops": 3, "trace": f"{a}->{b}->{c}->{d}. ANS: {d}"})

        a, b, c, d, d1, d2, d3, d4 = _distinct_symbols(rng, 8, used)
        used.update((a, b, c, d, d1, d2, d3, d4)); probe_syms.update((a, b, c, d, d1, d2, d3, d4))
        facts = [f"{a}->{b}", f"{d1}->{d2}", f"{b}->{c}", f"{d3}->{d4}", f"{c}->{d}"]
        rng.shuffle(facts)
        cats["HOP3-DIST"].append({"prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:", "expected": d, "hops": 3, "trace": f"{a}->{b}->{c}->{d}. ANS: {d}"})

        a, b, c, d, e = _distinct_symbols(rng, 5, used)
        used.update((a, b, c, d, e)); probe_syms.update((a, b, c, d, e))
        if rng.random() < 0.5:
            facts = [f"{a}->{b}", f"{c}->{d}", f"{d}->{e}"]
            trace = f"{a}->{b}->NONE. ANS: UNKNOWN"
        else:
            facts = [f"{a}->{b}", f"{b}->{c}", f"{d}->{e}"]
            trace = f"{a}->{b}->{c}->NONE. ANS: UNKNOWN"
        rng.shuffle(facts)
        cats["HOP3-BRK"].append({"prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:", "expected": "UNKNOWN", "hops": 3, "trace": trace})

        a, b, c, d, e = _distinct_symbols(rng, 5, used)
        used.update((a, b, c, d, e)); probe_syms.update((a, b, c, d, e))
        cats["HOP4-ZEROSHOT"].append({"prompt": f"Facts: {a}->{b}. {b}->{c}. {c}->{d}. {d}->{e}. Q: {a}? A:", "expected": e, "hops": 4, "trace": f"{a}->{b}->{c}->{d}->{e}. ANS: {e}"})

    return {"categories": cats}, probe_syms


def build_corpus(out_dir: Path, base_probes_path: Path, n_lines: int = 32780, seed: int = 11) -> dict:
    rng = random.Random(seed)
    base_forbidden = _extract_forbidden(base_probes_path)
    probes_obj, probe_syms = _build_probes(rng, base_forbidden, per_cat=24)
    all_forbidden = base_forbidden | probe_syms

    unique_syms: set[str] = set()
    lines: list[str] = []
    # 40% 2-hop (10% each of 4 views), 60% 3-hop (15% each of 4 views)
    for i in range(n_lines):
        bucket = i % 10
        if bucket < 4:
            if bucket == 0:
                a, b, c = _distinct_symbols(rng, 3, all_forbidden)
                unique_syms.update((a, b, c))
                lines.append(f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
            elif bucket == 1:
                a, b, c = _distinct_symbols(rng, 3, all_forbidden)
                unique_syms.update((a, b, c))
                lines.append(f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
            elif bucket == 2:
                a, b, c, d1, d2, d3, d4 = _distinct_symbols(rng, 7, all_forbidden)
                unique_syms.update((a, b, c, d1, d2, d3, d4))
                facts = [f"{a}->{b}", f"{d1}->{d2}", f"{b}->{c}", f"{d3}->{d4}"]
                rng.shuffle(facts)
                lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
            else:
                a, b, c, d = _distinct_symbols(rng, 4, all_forbidden)
                unique_syms.update((a, b, c, d))
                lines.append(f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A: {a}->{b}->NONE. ANS: UNKNOWN")
        else:
            kind = (bucket - 4) % 4
            if kind == 0:
                a, b, c, d = _distinct_symbols(rng, 4, all_forbidden)
                unique_syms.update((a, b, c, d))
                lines.append(f"Facts: {a}->{b}. {b}->{c}. {c}->{d}. Q: {a}? A: {a}->{b}->{c}->{d}. ANS: {d}")
            elif kind == 1:
                a, b, c, d = _distinct_symbols(rng, 4, all_forbidden)
                unique_syms.update((a, b, c, d))
                facts = [f"{a}->{b}", f"{b}->{c}", f"{c}->{d}"]
                rng.shuffle(facts)
                lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}->{d}. ANS: {d}")
            elif kind == 2:
                a, b, c, d, d1, d2, d3, d4 = _distinct_symbols(rng, 8, all_forbidden)
                unique_syms.update((a, b, c, d, d1, d2, d3, d4))
                facts = [f"{a}->{b}", f"{b}->{c}", f"{c}->{d}", f"{d1}->{d2}", f"{d3}->{d4}"]
                rng.shuffle(facts)
                lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}->{d}. ANS: {d}")
            else:
                a, b, c, d, e = _distinct_symbols(rng, 5, all_forbidden)
                unique_syms.update((a, b, c, d, e))
                if rng.random() < 0.5:
                    facts = [f"{a}->{b}", f"{c}->{d}", f"{d}->{e}"]
                    trace = f"{a}->{b}->NONE. ANS: UNKNOWN"
                else:
                    facts = [f"{a}->{b}", f"{b}->{c}", f"{d}->{e}"]
                    trace = f"{a}->{b}->{c}->NONE. ANS: UNKNOWN"
                rng.shuffle(facts)
                lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {trace}")

    rng.shuffle(lines)
    overlap_base = unique_syms & base_forbidden
    overlap_probes = unique_syms & probe_syms
    assert not overlap_base and not overlap_probes, f"Overlap detected: base={len(overlap_base)} probes={len(overlap_probes)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (out_dir / "train.txt").write_text(text, encoding="utf-8")
    (out_dir / "multihop_probes.json").write_text(json.dumps(probes_obj, indent=2), encoding="utf-8")
    return {
        "lines": len(lines),
        "bytes": len(text.encode("utf-8")),
        "unique_symbols": len(unique_syms),
        "probe_symbols": len(probe_syms),
        "overlap_base": len(overlap_base),
        "overlap_probes": len(overlap_probes),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build open-vocabulary 2-hop + 3-hop corpus and HOP4-ZEROSHOT probes.")
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-multihop-openvocab-v1"))
    p.add_argument("--base-probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--lines", type=int, default=32780)
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()
    print(json.dumps(build_corpus(args.out_dir, args.base_probes, n_lines=args.lines, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
