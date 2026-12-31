"""Build 1,024-byte open-vocabulary long-context 2-hop corpus and strictly unseen long-context probes."""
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


def _sample_symbol(rng: random.Random, long_sym: bool = False) -> str:
    if long_sym:
        # 7-10 char pronounceable/alnum symbol (~20-24 bytes per `x->y. ` edge) so 16/24 distractors span >350/>500B.
        syls = rng.randint(3, 4)
        s = "".join(rng.choice(CONS) + rng.choice(VOWS) for _ in range(syls)) + rng.choice(CONS)
        return (s + rng.choice(DIGITS)) if rng.random() < 0.35 else s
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


def _distinct_symbols(rng: random.Random, k: int, forbidden: set[str], long_sym: bool = False) -> list[str]:
    out: list[str] = []
    seen = set(forbidden)
    while len(out) < k:
        sym = _sample_symbol(rng, long_sym=long_sym)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _distractor_edges(rng: random.Random, n_edges: int, forbidden: set[str], long_sym: bool = True) -> tuple[list[str], set[str]]:
    syms = _distinct_symbols(rng, 2 * n_edges, forbidden, long_sym=long_sym)
    edges = [f"{syms[2 * i]}->{syms[2 * i + 1]}" for i in range(n_edges)]
    return edges, set(syms)


def _build_probes(rng: random.Random, forbidden: set[str], per_cat: int = 24) -> tuple[dict, set[str]]:
    cats: dict[str, list[dict]] = {
        "SHORT-HOP2-FWD": [],
        "LONG-HOP2-DIST16": [],
        "LONG-HOP2-DIST24": [],
        "LONG-HOP2-BRK16": [],
    }
    probe_syms: set[str] = set()
    used = set(forbidden)

    for _ in range(per_cat):
        # Short control (~45B)
        a, b, c = _distinct_symbols(rng, 3, used, long_sym=False)
        used.update((a, b, c)); probe_syms.update((a, b, c))
        cats["SHORT-HOP2-FWD"].append({
            "prompt": f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A:",
            "expected": c,
            "trace": f"{a}->{b}->{c}. ANS: {c}",
        })

        # LONG-HOP2-DIST16: target edges strictly in the first 3 edges (>300B before query)
        a, b, c = _distinct_symbols(rng, 3, used, long_sym=True)
        used.update((a, b, c)); probe_syms.update((a, b, c))
        d_edges, d_syms = _distractor_edges(rng, 16, used, long_sym=True)
        used |= d_syms; probe_syms |= d_syms
        front = [f"{a}->{b}", f"{b}->{c}"]
        rng.shuffle(front)
        facts = front + d_edges
        cats["LONG-HOP2-DIST16"].append({
            "prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:",
            "expected": c,
            "trace": f"{a}->{b}->{c}. ANS: {c}",
        })

        # LONG-HOP2-DIST24: target edges strictly in front (>450B before query)
        a, b, c = _distinct_symbols(rng, 3, used, long_sym=True)
        used.update((a, b, c)); probe_syms.update((a, b, c))
        d_edges, d_syms = _distractor_edges(rng, 24, used, long_sym=True)
        used |= d_syms; probe_syms |= d_syms
        front = [f"{a}->{b}", f"{b}->{c}"]
        rng.shuffle(front)
        facts = front + d_edges
        cats["LONG-HOP2-DIST24"].append({
            "prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:",
            "expected": c,
            "trace": f"{a}->{b}->{c}. ANS: {c}",
        })

        # LONG-HOP2-BRK16: broken chain placed in front (>300B before query)
        a, b, c, d = _distinct_symbols(rng, 4, used, long_sym=True)
        used.update((a, b, c, d)); probe_syms.update((a, b, c, d))
        d_edges, d_syms = _distractor_edges(rng, 16, used, long_sym=True)
        used |= d_syms; probe_syms |= d_syms
        front = [f"{a}->{b}", f"{c}->{d}"]
        rng.shuffle(front)
        facts = front + d_edges
        cats["LONG-HOP2-BRK16"].append({
            "prompt": f"Facts: {'. '.join(facts)}. Q: {a}? A:",
            "expected": "UNKNOWN",
            "trace": f"{a}->{b}->NONE. ANS: UNKNOWN",
        })

    return {"categories": cats}, probe_syms


def build_corpus(out_dir: Path, base_probes_path: Path, n_lines: int = 12000, seed: int = 19) -> dict:
    rng = random.Random(seed)
    base_forbidden = _extract_forbidden(base_probes_path)
    probes_obj, probe_syms = _build_probes(rng, base_forbidden, per_cat=24)
    all_forbidden = base_forbidden | probe_syms

    # Validate long-context prompt lengths strictly exceed flat 256B window.
    mean_bytes = {
        cat: round(sum(len(it["prompt"].encode("utf-8")) for it in items) / len(items), 1)
        for cat, items in probes_obj["categories"].items()
    }
    assert mean_bytes["LONG-HOP2-DIST16"] > 350.0, f"DIST16 too short: {mean_bytes['LONG-HOP2-DIST16']}"
    assert mean_bytes["LONG-HOP2-DIST24"] > 500.0, f"DIST24 too short: {mean_bytes['LONG-HOP2-DIST24']}"

    unique_syms: set[str] = set()
    lines: list[str] = []
    for _ in range(n_lines):
        r = rng.random()
        if r < 0.25:
            # 25% short/medium (0..6 distractors) for fast induction circuit formation.
            n_dist = 0 if rng.random() < 0.35 else rng.randint(2, 6)
            use_long = n_dist > 2 and rng.random() < 0.5
            a, b, c = _distinct_symbols(rng, 3, all_forbidden, long_sym=use_long)
            d_edges, d_syms = _distractor_edges(rng, n_dist, all_forbidden | {a, b, c}, long_sym=use_long)
            unique_syms.update((a, b, c)); unique_syms |= d_syms
            facts = [f"{a}->{b}", f"{b}->{c}", *d_edges]
            rng.shuffle(facts)
            lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
        elif r < 0.80:
            # 55% long-context (12..24 distractors, 400-780B)
            n_dist = rng.randint(12, 24)
            a, b, c = _distinct_symbols(rng, 3, all_forbidden, long_sym=True)
            d_edges, d_syms = _distractor_edges(rng, n_dist, all_forbidden | {a, b, c}, long_sym=True)
            unique_syms.update((a, b, c)); unique_syms |= d_syms
            facts = [f"{a}->{b}", f"{b}->{c}", *d_edges]
            rng.shuffle(facts)
            lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}")
        else:
            # 20% long-context broken (12..20 distractors -> UNKNOWN)
            n_dist = rng.randint(12, 20)
            a, b, c, d = _distinct_symbols(rng, 4, all_forbidden, long_sym=True)
            d_edges, d_syms = _distractor_edges(rng, n_dist, all_forbidden | {a, b, c, d}, long_sym=True)
            unique_syms.update((a, b, c, d)); unique_syms |= d_syms
            facts = [f"{a}->{b}", f"{c}->{d}", *d_edges]
            rng.shuffle(facts)
            lines.append(f"Facts: {'. '.join(facts)}. Q: {a}? A: {a}->{b}->NONE. ANS: UNKNOWN")

    rng.shuffle(lines)
    overlap_base = unique_syms & base_forbidden
    overlap_probes = unique_syms & probe_syms
    assert not overlap_base and not overlap_probes, f"Overlap: base={len(overlap_base)} probes={len(overlap_probes)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (out_dir / "train.txt").write_text(text, encoding="utf-8")
    (out_dir / "longctx_probes.json").write_text(json.dumps(probes_obj, indent=2), encoding="utf-8")
    return {
        "lines": len(lines),
        "bytes": len(text.encode("utf-8")),
        "dev_tail_bytes": int(len(text.encode("utf-8")) * 0.02),
        "mean_probe_bytes": mean_bytes,
        "unique_symbols": len(unique_syms),
        "probe_symbols": len(probe_syms),
        "overlap_base": len(overlap_base),
        "overlap_probes": len(overlap_probes),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build 1,024-byte open-vocab long-context hop-2 corpus.")
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-longctx-hop2-v1"))
    p.add_argument("--base-probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--lines", type=int, default=12000)
    p.add_argument("--seed", type=int, default=19)
    args = p.parse_args()
    print(json.dumps(build_corpus(args.out_dir, args.base_probes, n_lines=args.lines, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
