"""Corpus-to-flowers pipeline: builds a flower corpus from text sources, writes text configs, and trains them under the cap.

Flowers are cue-and-answer episodes woven into real text; the builder is `scripts/honey_flower_corpus.py` in the
sibling hexweave-gpu repo, which owns the episode templates. Rationale is in AGENTS.md, section "Flower pipeline".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # honey-world
BUILDER = ROOT.parent / "hexweave-gpu" / "scripts" / "honey_flower_corpus.py"
BUILDER_CWD = BUILDER.parents[1]
BASE_CONFIG = ROOT / "configs" / "text_lm_baseline_cross_s7.json"


def build_corpus(out: Path, sources: list[str] | None, train_bytes: int, cue_share: float, unpaired: bool, seed: int, families: Path | None = None) -> dict:
    """Runs the flower builder with the sibling repo as its working directory; returns the manifest."""
    if (out / "manifest.json").exists():
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    command = [sys.executable, "-B", str(BUILDER), "--out", str(out), "--train-bytes", str(train_bytes), "--cue-share", str(cue_share), "--seed", str(seed)]
    command += [part for spec in (sources or []) for part in ("--source", spec)]
    if unpaired:
        command.append("--unpaired")
    if families:
        command += ["--families", str(families)]
    result = subprocess.run(command, cwd=BUILDER_CWD, capture_output=True, text=True)
    if result.returncode != 0 or not (out / "manifest.json").exists():
        raise RuntimeError(f"flower builder failed (exit {result.returncode}): {result.stderr.strip()[-600:]}")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def write_configs(name: str, out: Path, steps: int, seeds: list[int], lm_weight: float = 1.0, jepa_weight: float = 0.0) -> list[Path]:
    """One text config per seed; every setting comes from the base text config except name, seed, steps and the corpus path."""
    paths = []
    for seed in seeds:
        config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
        config.update(name=f"{name}_s{seed}")
        config["train"].update(seed=seed, steps=steps, lm_weight=lm_weight, jepa_weight=jepa_weight)
        config["text"]["path"] = str(out / "train.txt")
        path = ROOT / "configs" / f"{name}_s{seed}.json"
        path.write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def main() -> None:
    """Entry point: python -m honey_world.flowers --name X [--train-bytes N] [--source NAME,WEIGHT,PATH] ... [--train]"""
    p = argparse.ArgumentParser(description="Build a flower corpus from text sources and, with --train, run it under the cap.")
    p.add_argument("--name", required=True, help="corpus folder name under work/corpora and run-name prefix")
    p.add_argument("--source", action="append", metavar="NAME,WEIGHT,PATH[,spaced]", help="builder source; default is the builder's own mix")
    p.add_argument("--train-bytes", type=int, default=26_883_156)
    p.add_argument("--cue-share", type=float, default=0.2186, help="episode bytes as a share of training bytes")
    p.add_argument("--unpaired", action="store_true", help="permute answers within each family (control corpus)")
    p.add_argument("--seed", type=int, default=20261214, help="corpus build seed")
    p.add_argument("--families", type=Path, help="JSON file of extra flower families; format: configs/flower-families.example.json")
    p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 11])
    p.add_argument("--jepa-weight", type=float, default=0.0, help="0 for the plain next-byte model, 0.5 to add StepJEPA")
    p.add_argument("--train", action="store_true", help="train the written configs under the cap (otherwise only build and write)")
    p.add_argument("--max-memory-mib", type=int, default=3584)
    args = p.parse_args()
    out = ROOT / "work" / "corpora" / args.name
    manifest = build_corpus(out, args.source, args.train_bytes, args.cue_share, args.unpaired, args.seed, args.families)
    paths = write_configs(args.name, out, args.steps, args.seeds, jepa_weight=args.jepa_weight)
    print(f"[flowers] {out.name}: {manifest['files']['train.txt']['bytes']:,} training bytes; configs {[p.name for p in paths]}", flush=True)
    if args.train:
        command = [sys.executable, "-m", "honey_world.bounded", "--max-memory-mib", str(args.max_memory_mib), "--config", *[str(p) for p in paths]]
        sys.exit(subprocess.call(command, cwd=ROOT))


if __name__ == "__main__":
    main()
