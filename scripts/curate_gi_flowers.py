"""Pre-curate a balanced 5-Flower General Intelligence local corpus (`gi-flowers-v1/train.txt`).

Mixes 100% local, authorized sources separated by DOC_END (0x03):
  - F1a Narrative & Coreference (TinyStories, ~35%)
  - F1b World Knowledge (WikiText, ~30%)
  - F1c Cross-Pollinated Cue-Gap (flower-cross, ~15%)
  - F2  Formal Multi-Hop Deduction (2-4 hops, ~10%)
  - F3+F5 Executable Arithmetic & Epistemic Abstention (~10%)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from honey_world.verifiers import generate_f2_deduction, generate_f3_arithmetic, generate_f5_abstention

DOC_END = b"\x03"


def _take_docs(path: Path, target_bytes: int, seed: int) -> list[bytes]:
    raw = path.read_bytes()
    # Respect the 2% dev tail rule: only sample from the first 96% of source train.txt
    safe_end = int(len(raw) * 0.96)
    parts = [p.strip() for p in raw[:safe_end].split(DOC_END) if len(p.strip()) >= 64]
    if len(parts) < 5:
        parts = [p.strip() for p in raw[:safe_end].split(b"\n\n") if len(p.strip()) >= 64]
    rng = random.Random(seed)
    rng.shuffle(parts)
    out, total = [], 0
    for p in parts:
        out.append(p)
        total += len(p) + 1
        if total >= target_bytes:
            break
    return out


def _gen_procedural(target_bytes: int, kind: str, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    out, total = [], 0
    while total < target_bytes:
        if kind == "F2":
            hops = rng.choice([2, 3, 4])
            item = generate_f2_deduction(rng, hops=hops)
            text = f"[FLOWER:F2_DEDUCTION] {item.prompt} A: {item.expected}"
        elif kind == "F3":
            item = generate_f3_arithmetic(rng)
            text = f"[FLOWER:F3_ARITHMETIC] {item.prompt} {item.expected}"
        else:
            item = generate_f5_abstention(rng)
            use_twin = rng.random() < 0.5
            p = item.twin_prompt if use_twin and item.twin_prompt else item.prompt
            a = item.twin_expected if use_twin and item.twin_expected else item.expected
            text = f"[FLOWER:F5_ABSTENTION] {p} A: {a}"
        b = text.encode("utf-8")
        out.append(b)
        total += len(b) + 1
    return out


def main() -> None:
    out_dir = Path(r"C:\Users\atooz\Programming\honey-world\work\corpora\gi-flowers-v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    tiny = Path(r"C:\Users\atooz\Programming\hexweave\work\corpora\tinystories\train.txt")
    wiki = Path(r"C:\Users\atooz\Programming\hexweave\work\corpora\wikitext\train.txt")
    fcross = Path(r"C:\Users\atooz\Programming\hexweave-gpu\work\corpora\flower-cross\train.txt")

    buckets: dict[str, list[bytes]] = {
        "F1a_tinystories": _take_docs(tiny, 7_000_000, seed=101),
        "F1b_wikitext": _take_docs(wiki, 6_000_000, seed=102),
        "F1c_flower_cross": _take_docs(fcross, 3_000_000, seed=103),
        "F2_deduction": _gen_procedural(2_000_000, "F2", seed=104),
        "F3_arithmetic": _gen_procedural(1_000_000, "F3", seed=105),
        "F5_abstention": _gen_procedural(1_000_000, "F5", seed=106),
    }

    all_docs: list[bytes] = []
    stats = {}
    for name, docs in buckets.items():
        b_count = sum(len(d) + 1 for d in docs)
        stats[name] = {"docs": len(docs), "bytes": b_count}
        all_docs.extend(docs)

    rng = random.Random(20261218)
    rng.shuffle(all_docs)
    payload = DOC_END.join(all_docs) + DOC_END
    out_path = out_dir / "train.txt"
    out_path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    manifest = {"total_bytes": len(payload), "total_docs": len(all_docs), "sha256": sha, "flowers": stats}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
