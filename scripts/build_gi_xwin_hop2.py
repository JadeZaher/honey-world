"""Build an exact 512-byte aligned cross-window 2-hop episodic memory corpus for Arm V8-M1.

Layout per episode (strictly ASCII UTF-8 = 1 byte/char):
  - Window 1 (bytes [0..255], exact 256B): `Facts: ...\\n` + neutral filler prose ending in `\\n`.
  - Window 2 (bytes [256..511], exact 256B): `Q: a? A: ...\\n` + neutral filler prose + `\\x03` (DOC_END) at byte 511.
Zero facts appear in Window 2, so pure single-window attention cannot solve `FWD/REV/DIST`.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

WINDOW = 256
DOC_END_CHAR = "\x03"

FILLER_SENTENCES = (
    "Notes on the quiet path by the river in calm weather.",
    "A lantern rested near the wooden bridge beside the reeds.",
    "Clouds drifted past the low ridge above the empty road.",
    "The morning air felt cool across the mossy stone wall.",
    "Small waves moved slowly along the shallow pebble bank.",
    "Shadows lengthened gently around the old garden gate.",
    "Leaves settled softly over the narrow gravel trail.",
    "A distant bell echoed faintly across the open field.",
)

# 64 clean pronounceable 3-5 char symbols -> 64*63*62 = 249,984 distinct 2-hop triples.
VOCAB_64 = (
    "alder", "ant", "ape", "ash", "aspen", "bass", "bat", "bee",
    "beech", "birch", "brier", "bug", "cat", "cedar", "clam", "clove",
    "cod", "cow", "crab", "crow", "deer", "doe", "dog", "dove",
    "duck", "elk", "elm", "emu", "fawn", "fern", "fig", "fir",
    "flax", "flea", "fly", "fox", "frog", "gull", "hare", "hawk",
    "hemp", "hen", "hog", "holly", "ibis", "jay", "kelp", "kite",
    "koi", "lamb", "larch", "lily", "lime", "lion", "loon", "lynx",
    "mare", "mink", "mint", "mole", "moss", "moth", "mule", "newt",
)


def _pad_window(header: str, rng: random.Random, end_doc: bool = False) -> str:
    """Pad `header` (must end with '\\n') with neutral filler to exact 256 ASCII bytes."""
    target = WINDOW - 1 if end_doc else WINDOW
    assert header.endswith("\n") and len(header) <= target - 1, f"Header too long: {len(header)}"
    parts = [header]
    cur_len = len(header)
    while cur_len + 1 < target:
        sent = rng.choice(FILLER_SENTENCES)
        chunk = sent + " "
        rem = (target - 1) - cur_len
        if len(chunk) <= rem:
            parts.append(chunk)
            cur_len += len(chunk)
        else:
            parts.append(chunk[:rem])
            cur_len += rem
            break
    out = "".join(parts)
    if len(out) < target - 1:
        out += " " * ((target - 1) - len(out))
    out += "\n"
    if end_doc:
        out += DOC_END_CHAR
    assert len(out.encode("ascii")) == WINDOW, f"Bad window len: {len(out.encode('ascii'))}"
    return out


def _make_episode(kind: str, rng: random.Random, forbidden_triples: set[tuple[str, str, str]]) -> dict:
    while True:
        if kind == "DIST":
            a, b, c, d1, d2, d3, d4 = rng.sample(VOCAB_64, 7)
        elif kind == "BRK":
            a, b, c, d = rng.sample(VOCAB_64, 4)
        else:
            a, b, c = rng.sample(VOCAB_64, 3)
        tri = (a, b, c)
        if tri not in forbidden_triples:
            break

    if kind == "FWD":
        w1_head = f"Facts: {a}->{b}. {b}->{c}.\n"
        ans = f"{a}->{b}->{c}. ANS: {c}"
        exp, hop1 = c, b
    elif kind == "REV":
        w1_head = f"Facts: {b}->{c}. {a}->{b}.\n"
        ans = f"{a}->{b}->{c}. ANS: {c}"
        exp, hop1 = c, b
    elif kind == "DIST":
        facts = [f"{a}->{b}", f"{d1}->{d2}", f"{b}->{c}", f"{d3}->{d4}"]
        rng.shuffle(facts)
        w1_head = f"Facts: {'. '.join(facts)}.\n"
        ans = f"{a}->{b}->{c}. ANS: {c}"
        exp, hop1 = c, b
    else:
        w1_head = f"Facts: {a}->{b}. {c}->{d}.\n"
        ans = f"{a}->{b}->NONE. ANS: UNKNOWN"
        exp, hop1 = "UNKNOWN", b

    prompt = f"Q: {a}? A:"
    w2_head = f"{prompt} {ans}\n"
    win1 = _pad_window(w1_head, rng, end_doc=False)
    win2 = _pad_window(w2_head, rng, end_doc=True)
    assert "Facts:" not in win2
    assert ord(win2[-1]) == 3
    return {
        "kind": kind,
        "triple": tri,
        "win1": win1,
        "win2": win2,
        "prompt": prompt,
        "gold": ans,
        "expected": exp,
        "hop1": hop1,
    }


def build(out_dir: Path, n_episodes: int = 6000, n_per_cat: int = 24, seed: int = 7) -> dict:
    assert len(VOCAB_64) == 64
    rng = random.Random(seed)
    kinds = ("FWD", "REV", "DIST", "BRK")

    # Build held-out probes first so train never contains any probe (a, b, c) triple.
    probe_triples: set[tuple[str, str, str]] = set()
    categories: dict[str, list[dict]] = {}
    for k in kinds:
        cat_name = f"XWIN-{k}"
        items: list[dict] = []
        for _ in range(n_per_cat):
            ep = _make_episode(k, rng, probe_triples)
            probe_triples.add(ep["triple"])
            items.append({
                "win1": ep["win1"],
                "win2": ep["win2"],
                "prompt": ep["prompt"],
                "gold": ep["gold"],
                "expected": ep["expected"],
                "hop1": ep["hop1"],
            })
        categories[cat_name] = items

    episodes: list[str] = []
    train_triples: set[tuple[str, str, str]] = set()
    for i in range(n_episodes):
        ep = _make_episode(kinds[i % 4], rng, probe_triples)
        train_triples.add(ep["triple"])
        episodes.append(ep["win1"] + ep["win2"])
    rng.shuffle(episodes)
    assert not (train_triples & probe_triples), "Train/probe triple overlap!"

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_text = "".join(episodes)
    corpus_bytes = corpus_text.encode("ascii")
    assert len(corpus_bytes) == n_episodes * 2 * WINDOW
    (out_dir / "train.txt").write_bytes(corpus_bytes)
    (out_dir / "xwin_probes.json").write_text(json.dumps({"window": WINDOW, "categories": categories}, indent=2), encoding="utf-8")
    return {
        "episodes": n_episodes,
        "bytes": len(corpus_bytes),
        "vocab": len(VOCAB_64),
        "probe_episodes": sum(len(v) for v in categories.values()),
        "triple_overlap": len(train_triples & probe_triples),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build 512-byte aligned cross-window hop-2 corpus.")
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-xwin-hop2-v1"))
    p.add_argument("--episodes", type=int, default=6000)
    p.add_argument("--per-cat", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    print(json.dumps(build(args.out_dir, n_episodes=args.episodes, n_per_cat=args.per_cat, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
