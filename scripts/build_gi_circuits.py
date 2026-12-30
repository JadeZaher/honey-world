"""Build the deterministic `gi-circuits-v1` multi-skill byte corpus and held-out probes."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

TARGET_BYTES = 4 * 1024 * 1024  # ~4 MiB

TRAIN_WORDS = [
    "oak", "elm", "ash", "fir", "ivy", "koi", "owl", "ram", "yak", "cod", "eel", "fox", "gnu", "jay", "pug",
    "ant", "bee", "cat", "dog", "elk", "fly", "hen", "hog", "kit", "pig", "rat", "sow", "ape", "bat", "bug",
    "cob", "cow", "cub", "doe", "emu", "ewe", "gar", "ibis", "lark", "lynx", "mink", "mole", "moth", "newt",
    "orca", "puma", "seal", "slug", "swan", "toad", "vole", "wasp", "wolf", "worm", "wren", "bass", "carp",
    "clam", "crab", "crow", "dace", "dove", "duck", "fawn", "flea", "frog", "gnat", "goat", "gull", "hare",
    "hawk", "kite", "lamb", "lion", "loon", "mare", "mice", "mule", "myna", "nape", "pike", "pony", "rook",
    "shad", "sole", "stag", "tern", "tick", "tuna", "yew", "pine", "birch", "cedar", "maple", "alder", "aspen",
    "beech", "brier", "broom", "caper", "clove", "cress", "daisy", "dill", "fern", "flax", "gorse", "grass",
    "hazel", "heath", "hemp", "holly", "hops", "iris", "jute", "kelp", "kudzu", "larch", "leek", "lilac",
    "lily", "lime", "lotus", "lupin", "mace", "mague", "moss", "myrrh", "nettle", "olive", "onion", "pansy",
    "peach", "pear", "pecan", "peony", "plum", "poppy", "reed", "rose", "rush", "sage", "sedge", "senna",
    "sloe", "sorrel", "spelt", "spruce", "sumac", "tansy", "thyme", "tulip", "vetch", "viola", "wheat", "willow",
]

EVAL_WORDS = [
    "jade", "ruby", "gold", "zinc", "teal", "flint", "amber", "coral", "agate", "beryl", "chalk", "chert",
    "clay", "coal", "cobalt", "copper", "quartz", "garnet", "granite", "gypsum", "iron", "ivory", "jasper",
    "kaolin", "lapis", "lead", "marble", "mica", "nickel", "ochre", "onyx", "opal", "pearl", "pewter", "pyrite",
    "shale", "silica", "silver", "slate", "steel", "sulfur", "talc", "tin", "topaz", "umber", "zircon", "bronze",
    "brass", "chrome", "nickel2", "cobalt2", "basalt", "pumice", "schist", "gneiss", "gabbro", "diorite", "rhyolite",
]


def _make_disjoint_pools(seed: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    alpha = "abcdefghjkmnpqrstuvwxyz"
    digits = "23456789"
    train = list(dict.fromkeys(TRAIN_WORDS))
    eval_ = list(dict.fromkeys(EVAL_WORDS))
    used = set(train) | set(eval_)
    while len(train) < 200:
        tok = f"{rng.choice(alpha)}{rng.choice(digits)}{rng.choice(alpha)}"
        if tok not in used:
            used.add(tok)
            train.append(tok)
    while len(eval_) < 80:
        tok = f"{rng.choice(alpha)}{rng.choice(digits)}{rng.choice(alpha)}"
        if tok not in used:
            used.add(tok)
            eval_.append(tok)
    return train[:200], eval_[:80]


def _collect_python_blocks(repo_root: Path) -> list[str]:
    blocks: list[str] = []
    for path in sorted((repo_root / "src" / "honey_world").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        for start in range(0, len(lines), 18):
            chunk = "\n".join(lines[start : start + 18]).strip()
            if len(chunk) >= 80:
                blocks.append(chunk + "\n\n")
    return blocks


def _story_example(rng: random.Random) -> str:
    heroes = ["Mara", "Theo", "Lina", "Bram", "Nora", "Owen", "Sera", "Jude"]
    places = ["harbor", "meadow", "orchard", "ridge", "canyon", "village", "forest", "bridge"]
    objects = ["lantern", "compass", "notebook", "kettle", "satchel", "whistle", "map", "key"]
    weather = ["cool", "bright", "misty", "quiet", "breezy", "clear", "golden", "calm"]
    h1, h2 = rng.sample(heroes, 2)
    pl, obj, w = rng.choice(places), rng.choice(objects), rng.choice(weather)
    return (
        f"Once upon a time on a {w} morning, {h1} walked to the {pl} carrying a {obj}. "
        f"{h2} met {h1} by the gate, checked the path ahead, and shared a brief note before returning home.\n\n"
    )


def _graph_views(rng: random.Random, pool: list[str]) -> list[str]:
    a, b, c, d, x, y, z, w = rng.sample(pool, 8)
    out = [
        f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n",
        f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n",
        f"Facts: {a}->{b}. {x}->{y}. {b}->{c}. {z}->{w}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n",
        f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A: {a}->{b}->NONE. ANS: UNKNOWN\n",
    ]
    if rng.random() < 0.25:
        out.append(f"Facts: {a}->{b}. Q: {a}? A: {a}->{b}. ANS: {b}\n")
        out.append(f"Facts: {c}->{d}. Q: {a}? A: {a}->NONE. ANS: UNKNOWN\n")
    return out


def _arith_example(rng: random.Random) -> str:
    a, b, c = rng.randint(2, 49), rng.randint(2, 49), rng.randint(1, 20)
    s1 = a + b
    if rng.random() < 0.5:
        s2 = s1 - c
        return f"Compute: {a} + {b} - {c}. Trace: [calc:{a}+{b}=>{s1}] [calc:{s1}-{c}=>{s2}]. ANS: {s2}\n"
    s2 = s1 + c
    return f"Compute: {a} + {b} + {c}. Trace: [calc:{a}+{b}=>{s1}] [calc:{s1}+{c}=>{s2}]. ANS: {s2}\n"


def _abstention_pair(rng: random.Random, pool: list[str]) -> list[str]:
    k1, k2, v1 = rng.sample(pool, 3)
    return [
        f"Context: {k1} has value {v1}. Q: value of {k1}? ANS: {v1}\n",
        f"Context: {k1} has value {v1}. Q: value of {k2}? ANS: UNKNOWN\n",
    ]


def _build_probes(rng: random.Random, eval_pool: list[str], n_per_cat: int = 24) -> dict:
    probes: dict[str, list[dict]] = {
        "HOP2-FWD": [], "HOP2-REV": [], "HOP2-DIST": [],
        "BROKEN-UNKNOWN": [], "HOP3-ZEROSHOT": [], "ARITH": [], "STORY": [],
    }
    for _ in range(n_per_cat):
        a, b, c, d, x, y, z, w = rng.sample(eval_pool, 8)
        probes["HOP2-FWD"].append({
            "prompt": f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A:", "expected": c, "hop1": b,
        })
        probes["HOP2-REV"].append({
            "prompt": f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A:", "expected": c, "hop1": b,
        })
        probes["HOP2-DIST"].append({
            "prompt": f"Facts: {a}->{b}. {x}->{y}. {b}->{c}. {z}->{w}. Q: {a}? A:", "expected": c, "hop1": b,
        })
        probes["BROKEN-UNKNOWN"].append({
            "prompt": f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A:", "expected": "UNKNOWN", "hop1": b,
        })
        probes["HOP3-ZEROSHOT"].append({
            "prompt": f"Facts: {a}->{b}. {b}->{c}. {c}->{d}. Q: {a}? A:", "expected": d, "hop1": b,
        })
        n1, n2, n3 = rng.randint(5, 45), rng.randint(5, 45), rng.randint(1, 15)
        ans = n1 + n2 - n3
        probes["ARITH"].append({
            "prompt": f"Compute: {n1} + {n2} - {n3}. Trace:", "expected": str(ans), "hop1": None,
        })
        probes["STORY"].append({
            "prompt": "Once upon a time on a", "expected": "", "hop1": None,
        })
    return {"seed": 7, "eval_pool_size": len(eval_pool), "n_per_category": n_per_cat, "categories": probes}


def _build_contrastive_quads(rng: random.Random, train_pool: list[str], n_quads: int = 2000, window: int = 256) -> np.ndarray:
    """Build [n_quads, 4, window] uint8 matched 4-view graph windows (fwd, rev, dist, broken) from train_pool only."""
    quads = np.full((n_quads, 4, window), 10, dtype=np.uint8)  # '\n' padded so every window ends cleanly on '\n'
    for qi in range(n_quads):
        # Sample up to 4 matched symbol tuples so all 4 views share the exact same sampled symbols
        tuples = [rng.sample(train_pool, 8) for _ in range(4)]
        for vi in range(4):
            buf = bytearray()
            for a, b, c, d, x, y, z, w in tuples:
                if vi == 0:
                    line = f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n"
                elif vi == 1:
                    line = f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n"
                elif vi == 2:
                    line = f"Facts: {a}->{b}. {x}->{y}. {b}->{c}. {z}->{w}. Q: {a}? A: {a}->{b}->{c}. ANS: {c}\n"
                else:
                    line = f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A: {a}->{b}->NONE. ANS: UNKNOWN\n"
                enc = line.encode("utf-8")
                if len(buf) + len(enc) <= window:
                    buf.extend(enc)
                else:
                    break
            quads[qi, vi, : len(buf)] = np.frombuffer(buf, dtype=np.uint8)
    return quads


def build_corpus(out_dir: Path, repo_root: Path, target_bytes: int = TARGET_BYTES, seed: int = 7) -> dict:
    rng = random.Random(seed)
    train_pool, eval_pool = _make_disjoint_pools(seed)
    py_blocks = _collect_python_blocks(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[str] = []
    byte_counts = {"fluency": 0, "graph": 0, "arith": 0, "abstain": 0}
    targets = {"fluency": 0.45, "graph": 0.30, "arith": 0.15, "abstain": 0.10}
    total = 0
    while total < target_bytes:
        denom = max(total, 1)
        deficits = {k: targets[k] - (byte_counts[k] / denom) for k in targets}
        key = max(deficits, key=deficits.__getitem__)
        if key == "fluency":
            piece = rng.choice(py_blocks) if (py_blocks and rng.random() < 0.5) else _story_example(rng)
        elif key == "graph":
            piece = "".join(_graph_views(rng, train_pool))
        elif key == "arith":
            piece = _arith_example(rng)
        else:
            piece = "".join(_abstention_pair(rng, train_pool))
        chunks.append(piece)
        n = len(piece.encode("utf-8"))
        byte_counts[key] += n
        total += n

    train_path = out_dir / "train.txt"
    train_path.write_text("".join(chunks), encoding="utf-8")
    probes_data = _build_probes(random.Random(seed + 101), eval_pool, n_per_cat=24)
    probes_path = out_dir / "probes.json"
    probes_path.write_text(json.dumps(probes_data, indent=2), encoding="utf-8")
    quads = _build_contrastive_quads(random.Random(seed + 202), train_pool, n_quads=2000, window=256)
    quads_path = out_dir / "contrastive_quads.npy"
    np.save(quads_path, quads)
    return {
        "train_path": str(train_path),
        "probes_path": str(probes_path),
        "quads_path": str(quads_path),
        "quads_shape": list(quads.shape),
        "total_bytes": total,
        "shares": {k: round(v / max(total, 1), 4) for k, v in byte_counts.items()},
        "train_pool": len(train_pool),
        "eval_pool": len(eval_pool),
        "overlap": len(set(train_pool) & set(eval_pool)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build gi-circuits-v1 corpus and held-out probes.")
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-circuits-v1"))
    p.add_argument("--target-bytes", type=int, default=TARGET_BYTES)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    stats = build_corpus(args.out_dir, Path.cwd(), target_bytes=args.target_bytes, seed=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
