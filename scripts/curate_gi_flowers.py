"""Pre-curate balanced 6-Flower General Intelligence local corpus (`gi-flowers-v2/train.txt`).

Upgrades over `gi-flowers-v1` addressing Process Audit Findings #1 & #4:
  1. 100% explicit flower headers (`[FLOWER:F1A_STORY]` .. `[FLOWER:F5_ABSTENTION]`) with 1-to-1 collision-free region IDs `0..5`.
  2. Multi-episode packed procedural blocks (~650-900 B per `DOC_END = 0x03`) so procedural document counts match prose
     document counts — eliminating the 74% `0x03 -> [FLOWER:F2_DEDUCTION]` transition skew.
  3. Decomposed scratchpad traces (`Trace:` / `Steps:` + `A:`) and diverse templates on F2, F3, and F5.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from honey_world.verifiers import generate_f2_deduction, generate_f3_arithmetic, generate_f5_abstention

DOC_END = b"\x03"


def _take_tagged_docs(path: Path, header: str, target_bytes: int, seed: int) -> list[bytes]:
    raw = path.read_bytes()
    safe_end = int(len(raw) * 0.96)  # strictly respect the held-out dev tail rule
    parts = [p.strip() for p in raw[:safe_end].split(DOC_END) if len(p.strip()) >= 80]
    if len(parts) < 5:
        parts = [p.strip() for p in raw[:safe_end].split(b"\n\n") if len(p.strip()) >= 80]
    rng = random.Random(seed)
    rng.shuffle(parts)
    prefix = f"[FLOWER:{header}] ".encode("utf-8")
    out, total = [], 0
    for p in parts:
        clean = p.replace(DOC_END, b"\n").strip()
        tagged = prefix + clean
        out.append(tagged)
        total += len(tagged) + 1
        if total >= target_bytes:
            break
    return out


def _gen_packed_procedural(target_bytes: int, kind: str, seed: int, min_block_bytes: int = 720) -> list[bytes]:
    """Pack related procedural episodes (with intermediate scratchpad steps) into prose-sized documents."""
    rng = random.Random(seed)
    out, total = [], 0
    header_map = {"F2": "F2_DEDUCTION", "F3": "F3_ARITHMETIC", "F5": "F5_ABSTENTION"}
    header = header_map[kind]
    while total < target_bytes:
        lines = [f"[FLOWER:{header}]"]
        block_len = len(lines[0])
        while block_len < min_block_bytes:
            if kind == "F2":
                item = generate_f2_deduction(rng, hops=rng.choice([2, 3, 4]))
                use_twin = rng.random() < 0.5
                p = item.twin_prompt if use_twin and item.twin_prompt else item.prompt
                tr = item.twin_trace if use_twin and item.twin_trace else item.trace
                ans = item.twin_expected if use_twin and item.twin_expected else item.expected
                line = f"{p} Trace: {tr}. A: {ans}"
            elif kind == "F3":
                item = generate_f3_arithmetic(rng)
                use_twin = rng.random() < 0.5
                p = item.twin_prompt if use_twin and item.twin_prompt else item.prompt
                tr = item.twin_trace if use_twin and item.twin_trace else item.trace
                ans = item.twin_expected if use_twin and item.twin_expected else item.expected
                line = f"{p} Steps: {tr} A: {ans}"
            else:
                item = generate_f5_abstention(rng)
                use_twin = rng.random() < 0.5
                p = item.twin_prompt if use_twin and item.twin_prompt else item.prompt
                ans = item.twin_expected if use_twin and item.twin_expected else item.expected
                line = f"{p} A: {ans}"
            lines.append(line)
            block_len += len(line) + 1
        doc_bytes = "\n".join(lines).encode("utf-8")
        out.append(doc_bytes)
        total += len(doc_bytes) + 1
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prog_root = repo_root.parent
    out_dir = repo_root / "work" / "corpora" / "gi-flowers-v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiny = prog_root / "hexweave" / "work" / "corpora" / "tinystories" / "train.txt"
    wiki = prog_root / "hexweave" / "work" / "corpora" / "wikitext" / "train.txt"
    fcross = prog_root / "hexweave-gpu" / "work" / "corpora" / "flower-cross" / "train.txt"

    buckets: dict[str, list[bytes]] = {
        "F1a_tinystories": _take_tagged_docs(tiny, "F1A_STORY", 7_000_000, seed=201),
        "F1b_wikitext": _take_tagged_docs(wiki, "F1B_WIKI", 6_000_000, seed=202),
        "F1c_flower_cross": _take_tagged_docs(fcross, "F1C_CROSS", 3_000_000, seed=203),
        "F2_deduction": _gen_packed_procedural(2_000_000, "F2", seed=204),
        "F3_arithmetic": _gen_packed_procedural(1_000_000, "F3", seed=205),
        "F5_abstention": _gen_packed_procedural(1_000_000, "F5", seed=206),
    }

    all_docs: list[bytes] = []
    stats = {}
    for name, docs in buckets.items():
        b_count = sum(len(d) + 1 for d in docs)
        stats[name] = {"docs": len(docs), "bytes": b_count, "mean_doc_bytes": round(b_count / max(len(docs), 1), 1)}
        all_docs.extend(docs)

    rng = random.Random(20261219)
    rng.shuffle(all_docs)
    payload = DOC_END.join(all_docs) + DOC_END
    out_path = out_dir / "train.txt"
    out_path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    manifest = {"version": "gi-flowers-v2", "total_bytes": len(payload), "total_docs": len(all_docs), "sha256": sha, "flowers": stats}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
