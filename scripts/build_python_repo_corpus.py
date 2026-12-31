"""Build the honey-world Python repository + git diffs corpus for Arm V8-M2 specialist tile training."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HELD_OUT_RELPATHS = (
    "scripts/eval_multihop_probes.py",
    "tests/test_v7_differential.py",
    "tests/test_specialist_v8m2.py",
)

PY_PROBES = [
    {"name": "quantize_fn", "prompt": "def quantize_tile_weights("},
    {"name": "resident_cls", "prompt": "class ResidentCache:\n    \"\"\""},
    {"name": "torch_imports", "prompt": "import torch\nimport torch.nn.functional as F\n\ndef "},
    {"name": "nograd_fn", "prompt": "@torch.no_grad()\ndef "},
    {"name": "dataclass_cfg", "prompt": "from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass "},
    {"name": "packed_slab", "prompt": "class PackedSlabStore(PageStore):\n    def "},
    {"name": "pytest_fn", "prompt": "def test_"},
    {"name": "argparse_main", "prompt": "def main() -> None:\n    p = argparse.ArgumentParser("},
]


def build_repo_corpus(repo_root: Path, out_dir: Path, n_commits: int = 40) -> dict:
    py_files: list[Path] = []
    for sub in ("src", "scripts", "tests"):
        base = repo_root / sub
        if base.exists():
            py_files.extend(sorted(base.rglob("*.py")))

    held_set = set(HELD_OUT_RELPATHS)
    train_chunks: list[str] = []
    dev_chunks: list[str] = []

    for path in py_files:
        rel = path.relative_to(repo_root).as_posix()
        txt = path.read_text(encoding="utf-8", errors="replace")
        block = f"\x03\n# FILE: {rel}\n{txt}\n"
        if rel in held_set:
            dev_chunks.append(block)
        else:
            train_chunks.append(block)

    diff_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "log", "-p", f"-n{n_commits}", "--", "src/", "scripts/", "tests/"],
        text=True,
        errors="replace",
    )
    train_chunks.append(f"\x03\n# GIT DIFFS (last {n_commits} commits)\n{diff_out}\n")

    # Place held-out Python files strictly at the end so ByteCorpus(dev_fraction=0.02) keeps them untouched.
    full_text = "".join(train_chunks) + "".join(dev_chunks)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_text(full_text, encoding="utf-8")
    (out_dir / "py_probes.json").write_text(json.dumps({"probes": PY_PROBES}, indent=2), encoding="utf-8")

    raw_bytes = full_text.encode("utf-8")
    dev_bytes = int(len(raw_bytes) * 0.02)
    return {
        "total_py_files": len(py_files),
        "held_out_files": [r for r in HELD_OUT_RELPATHS if (repo_root / r).exists()],
        "bytes": len(raw_bytes),
        "git_diff_bytes": len(diff_out.encode("utf-8")),
        "dev_tail_bytes": dev_bytes,
        "held_out_bytes": len("".join(dev_chunks).encode("utf-8")),
        "probes": len(PY_PROBES),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build honey-world Python + git diffs specialist corpus.")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("work/corpora/honey-world-python-v1"))
    p.add_argument("--commits", type=int, default=40)
    args = p.parse_args()
    print(json.dumps(build_repo_corpus(args.repo, args.out_dir, n_commits=args.commits), indent=2))


if __name__ == "__main__":
    main()
