"""Build unified multi-skill V9 training corpus (`gi-unified-v9/train.txt`) with strict zero probe overlap."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DOC_END = "\x03"


def _load_probe_prompts(root: Path) -> set[str]:
    bad: set[str] = set()
    for rel in (
        "gi-varhop-openvocab-v1/varhop_probes.json",
        "gi-circuits-v1/probes.json",
        "py-fim-ast-v1/fim_probes.json",
        "gi-xwin-hop2-v1/xwin_probes.json",
    ):
        fp = root / rel
        if not fp.exists():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for cat, items in data.get("categories", {}).items():
            if cat == "STORY":
                continue
            for it in items:
                if it.get("prompt"):
                    bad.add(it["prompt"].strip())
    return bad


def build_unified(corpora_root: Path, out_dir: Path, n_episodes: int = 24000, seed: int = 29) -> dict:
    rng = random.Random(seed)
    probe_prompts = _load_probe_prompts(corpora_root)

    # 1. Variable-hop (1..4 + BRK-ABSENT)
    vh_lines = [ln.strip() for ln in (corpora_root / "gi-varhop-openvocab-v1/train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    # 2. Circuits ([calc:...], stories, abstention)
    circ_raw = (corpora_root / "gi-circuits-v1/train.txt").read_text(encoding="utf-8")
    circ_blocks = [b.strip() for b in circ_raw.split("\n\n") if b.strip() and 20 <= len(b.strip()) <= 240]
    if len(circ_blocks) < 1000:
        circ_blocks = [ln.strip() for ln in circ_raw.splitlines() if 25 <= len(ln.strip()) <= 240]
    # 3. Python SYNTH-FIM + BUG-FIX (filtered strictly vs fim_probes.json)
    fim_raw = (corpora_root / "py-fim-ast-v1/train.txt").read_text(encoding="utf-8")
    fim_blocks: list[str] = []
    filtered_fim = 0
    for blk in fim_raw.split("<END>"):
        s = blk.strip()
        if not s:
            continue
        if "<BUG>" in s and "<FIX>\n" in s:
            s = s[s.find("<BUG>") :]
            prompt = s[: s.find("<FIX>\n") + len("<FIX>\n")].strip()
        elif "<PRE>" in s and "<MID>\n" in s:
            s = s[s.find("<PRE>") :]
            prompt = s[: s.find("<MID>\n") + len("<MID>\n")].strip()
        else:
            continue
        if prompt in probe_prompts:
            filtered_fim += 1
            continue
        ep = s + "\n<END>"
        if len(ep.encode("utf-8")) <= 240:
            fim_blocks.append(ep)
    # 4. Cross-window Facts -> Q episodes
    xw_raw = (corpora_root / "gi-xwin-hop2-v1/train.txt").read_text(encoding="utf-8")
    xw_blocks = [b.strip() for b in xw_raw.split(DOC_END) if b.strip()]

    assert vh_lines and circ_blocks and fim_blocks and xw_blocks, "Missing source corpus blocks!"

    # Mix: 35% var-hop, 25% circuits/calc/story, 25% Python FIM/bug-fix, 15% cross-window
    n_vh = int(n_episodes * 0.35)
    n_ci = int(n_episodes * 0.25)
    n_fi = int(n_episodes * 0.25)
    n_xw = n_episodes - n_vh - n_ci - n_fi

    chosen: list[str] = []
    chosen.extend(rng.choice(vh_lines) for _ in range(n_vh))
    chosen.extend(rng.choice(circ_blocks) for _ in range(n_ci))
    chosen.extend(rng.choice(fim_blocks) for _ in range(n_fi))
    chosen.extend(rng.choice(xw_blocks) for _ in range(n_xw))
    rng.shuffle(chosen)

    # Strict final leak check against all 4 probe prompt sets (ignoring short substring matches).
    overlap = sum(1 for ep in chosen if any(ep.startswith(p_str) for p_str in probe_prompts if len(p_str) >= 16))
    assert overlap == 0, f"Found {overlap} probe prompt overlap(s) in unified corpus!"
    blob = "".join(ep + "\n" + DOC_END for ep in chosen)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_bytes(blob.encode("utf-8"))
    manifest = {
        "episodes": len(chosen),
        "bytes": len(blob.encode("utf-8")),
        "doc_end_count": blob.count(DOC_END),
        "counts": {"varhop": n_vh, "circuits_calc_story": n_ci, "py_fim_bugfix": n_fi, "xwin": n_xw},
        "filtered_fim_overlaps": filtered_fim,
        "probe_prompt_count": len(probe_prompts),
        "seed": seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build unified V9 multi-skill training corpus.")
    p.add_argument("--corpora-root", type=Path, default=Path("work/corpora"))
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/gi-unified-v9"))
    p.add_argument("--episodes", type=int, default=24000)
    p.add_argument("--seed", type=int, default=29)
    args = p.parse_args()
    print(json.dumps(build_unified(args.corpora_root, args.out_dir, n_episodes=args.episodes, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
