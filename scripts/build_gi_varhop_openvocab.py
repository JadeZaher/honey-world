"""Build open-vocabulary variable-hop (1..4) deduction corpus with unambiguous BRK-ABSENT and unseen HOP5/HOP6-ZEROSHOT."""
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
        for items in data.get("categories", {}).values():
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
    if kind < 0.40:
        s = rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
        return s + rng.choice(CONS) if rng.random() < 0.45 else s
    if kind < 0.78:
        return (
            rng.choice(CONS) + rng.choice(VOWS) + rng.choice(CONS)
            + rng.choice(VOWS) + rng.choice(CONS)
        )
    ln = rng.randint(3, 4)
    chars = [rng.choice(ALNUM) for _ in range(ln)]
    chars[rng.randrange(ln)] = rng.choice(DIGITS)
    chars[0] = rng.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(chars)


def _distinct_symbols(rng: random.Random, k: int, forbidden: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(forbidden)
    while len(out) < k:
        sym = _sample_symbol(rng)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _make_chain_line(
    rng: random.Random,
    hops: int,
    mode: str,
    pool: set[str],
    record_syms: set[str],
) -> dict:
    assert mode in ("fwd", "rev", "dist")
    n_chain = hops + 1
    n_dist = 4 if mode == "dist" else 0
    syms = _distinct_symbols(rng, n_chain + n_dist, pool)
    record_syms.update(syms)
    chain = syms[:n_chain]
    facts = [f"{chain[i]}->{chain[i + 1]}" for i in range(hops)]
    if mode == "dist":
        d1, d2, d3, d4 = syms[n_chain:]
        facts.extend([f"{d1}->{d2}", f"{d3}->{d4}"])
    if mode in ("rev", "dist"):
        if hops == 2 and mode == "rev":
            facts = [facts[1], facts[0]]
        else:
            orig = list(facts)
            rng.shuffle(facts)
            if facts == orig and len(facts) > 1:
                facts[0], facts[-1] = facts[-1], facts[0]
    prompt = f"Facts: {'. '.join(facts)}. Q: {chain[0]}? A:"
    trace = f"{'->'.join(chain)}. ANS: {chain[-1]}"
    return {
        "prompt": prompt,
        "trace": trace,
        "line": f"{prompt} {trace}",
        "expected": chain[-1],
        "hops": hops,
    }


def _make_absent_line(
    rng: random.Random,
    pool: set[str],
    record_syms: set[str],
) -> dict:
    """Unambiguous BRK-ABSENT: queried start symbol `a` has zero outgoing edges in Facts."""
    n_edges = rng.randint(1, 3)
    syms = _distinct_symbols(rng, 1 + 2 * n_edges, pool)
    record_syms.update(syms)
    q_sym = syms[0]
    facts = [f"{syms[1 + 2 * i]}->{syms[2 + 2 * i]}" for i in range(n_edges)]
    rng.shuffle(facts)
    prompt = f"Facts: {'. '.join(facts)}. Q: {q_sym}? A:"
    trace = f"{q_sym}->NONE. ANS: UNKNOWN"
    return {
        "prompt": prompt,
        "trace": trace,
        "line": f"{prompt} {trace}",
        "expected": "UNKNOWN",
        "hops": 0,
    }


def _build_probes(rng: random.Random, forbidden: set[str], per_cat: int = 24) -> tuple[dict, set[str]]:
    cats: dict[str, list[dict]] = {
        "HOP1": [],
        "HOP2": [],
        "HOP3": [],
        "HOP4-FWD": [],
        "HOP4-REV": [],
        "HOP4-DIST": [],
        "BRK-ABSENT": [],
        "HOP5-ZEROSHOT": [],
        "HOP6-ZEROSHOT": [],
    }
    probe_syms: set[str] = set()
    used = set(forbidden)

    for _ in range(per_cat):
        for cat, hops, mode in (
            ("HOP1", 1, "fwd"),
            ("HOP2", 2, rng.choice(["fwd", "rev"])),
            ("HOP3", 3, rng.choice(["fwd", "rev"])),
            ("HOP4-FWD", 4, "fwd"),
            ("HOP4-REV", 4, "rev"),
            ("HOP4-DIST", 4, "dist"),
            ("HOP5-ZEROSHOT", 5, "fwd"),
            ("HOP6-ZEROSHOT", 6, "fwd"),
        ):
            rec = _make_chain_line(rng, hops, mode, used, probe_syms)
            used.update(SYM_RE.findall(rec["line"]))
            cats[cat].append({k: rec[k] for k in ("prompt", "expected", "hops", "trace")})
        rec_b = _make_absent_line(rng, used, probe_syms)
        used.update(SYM_RE.findall(rec_b["line"]))
        cats["BRK-ABSENT"].append({k: rec_b[k] for k in ("prompt", "expected", "hops", "trace")})

    return {"categories": cats}, probe_syms


def verify_terminal_line(line: str) -> None:
    """Assert every training/probe line obeys exact terminal-node or absent-start ground truth."""
    assert len(line.encode("utf-8")) <= 240, f"Line exceeds 240B WINDOW safety cap ({len(line)}B): {line}"
    m = re.match(r"^Facts: (.+)\. Q: ([A-Za-z0-9]+)\? A: (.+)\. ANS: ([A-Za-z0-9]+)$", line)
    assert m, f"Malformed line: {line}"
    facts_str, q_sym, trace_str, ans = m.groups()
    edges: dict[str, str] = {}
    for part in facts_str.split(". "):
        u, v = part.split("->")
        assert u not in edges, f"Duplicate outgoing edge from {u} in {line}"
        edges[u] = v
    if q_sym not in edges:
        assert trace_str == f"{q_sym}->NONE" and ans == "UNKNOWN", f"Bad BRK-ABSENT: {line}"
    else:
        cur = q_sym
        chain = [cur]
        while cur in edges:
            cur = edges[cur]
            assert cur not in chain, f"Cycle in {line}"
            chain.append(cur)
        assert trace_str == "->".join(chain) and ans == chain[-1], f"Bad chain ground truth: {line}"


def build_corpus(out_dir: Path, base_probes_path: Path, n_lines: int = 36000, seed: int = 19) -> dict:
    rng = random.Random(seed)
    base_forbidden = _extract_forbidden(base_probes_path)
    probes_obj, probe_syms = _build_probes(rng, base_forbidden, per_cat=24)
    for items in probes_obj["categories"].values():
        for item in items:
            verify_terminal_line(f"{item['prompt']} {item['trace']}")
    all_forbidden = base_forbidden | probe_syms

    # Exact distribution across 20-line cycles:
    # 1-hop: 15% (3/20), 2-hop: 25% (5/20), 3-hop: 25% (5/20), 4-hop: 25% (5/20), BRK-ABSENT: 10% (2/20)
    unique_syms: set[str] = set()
    lines: list[str] = []
    counts: dict[str, int] = {"hop1": 0, "hop2": 0, "hop3": 0, "hop4": 0, "brk_absent": 0}
    max_bytes = 0
    for i in range(n_lines):
        b = i % 20
        if b < 3:
            rec = _make_chain_line(rng, 1, "fwd", all_forbidden, unique_syms)
            counts["hop1"] += 1
        elif b < 8:
            mode = ("fwd", "rev", "dist")[(b - 3) % 3]
            rec = _make_chain_line(rng, 2, mode, all_forbidden, unique_syms)
            counts["hop2"] += 1
        elif b < 13:
            mode = ("fwd", "rev", "dist")[(b - 8) % 3]
            rec = _make_chain_line(rng, 3, mode, all_forbidden, unique_syms)
            counts["hop3"] += 1
        elif b < 18:
            mode = ("fwd", "rev", "dist")[(b - 13) % 3]
            rec = _make_chain_line(rng, 4, mode, all_forbidden, unique_syms)
            counts["hop4"] += 1
        else:
            rec = _make_absent_line(rng, all_forbidden, unique_syms)
            counts["brk_absent"] += 1
        line = rec["line"]
        verify_terminal_line(line)
        max_bytes = max(max_bytes, len(line.encode("utf-8")))
        lines.append(line)

    rng.shuffle(lines)
    overlap_base = unique_syms & base_forbidden
    overlap_probes = unique_syms & probe_syms
    assert not overlap_base and not overlap_probes, (
        f"Overlap detected: base={len(overlap_base)} probes={len(overlap_probes)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (out_dir / "train.txt").write_text(text, encoding="utf-8")
    (out_dir / "varhop_probes.json").write_text(json.dumps(probes_obj, indent=2), encoding="utf-8")
    manifest = {
        "lines": len(lines),
        "bytes": len(text.encode("utf-8")),
        "max_line_bytes": max_bytes,
        "counts": counts,
        "unique_symbols": len(unique_syms),
        "probe_symbols": len(probe_syms),
        "overlap_base": len(overlap_base),
        "overlap_probes": len(overlap_probes),
        "probe_categories": list(probes_obj["categories"].keys()),
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build open-vocabulary variable-hop (1..4) corpus and HOP5/HOP6-ZEROSHOT probes.")
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-varhop-openvocab-v1"))
    p.add_argument("--base-probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--lines", type=int, default=36000)
    p.add_argument("--seed", type=int, default=19)
    args = p.parse_args()
    print(json.dumps(build_corpus(args.out_dir, args.base_probes, n_lines=args.lines, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
