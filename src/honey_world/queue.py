"""Generic config-driven queue runner: executes JSON configs sequentially and prints a leaderboard."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from .config import RunConfig
from .train import run_from_config


def run_queue(config_paths: list[Path], out_root: Path = Path("work/runs"), force: bool = False) -> list[dict]:
    reports = []
    for path in config_paths:
        cfg = RunConfig.from_json(path)
        run_dir = out_root / cfg.name
        report_path = run_dir / "report.json"
        if report_path.is_file() and not force:
            print(f"[queue] skipping {cfg.name} (already has {report_path})", flush=True)
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        print(f"\n=== [queue] starting {cfg.name} ({path}) ===", flush=True)
        rep = run_from_config(cfg, out_dir=run_dir)
        reports.append(rep)

    print("\n=== HONEY-WORLD QUEUE LEADERBOARD ===", flush=True)
    header = f"{'Run':32s} | {'ID acc':>6s} | {'ID both':>7s} | {'ID eff':>8s} | {'OOD acc':>7s} | {'OOD both':>8s} | {'OOD eff':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in reports:
        rid, rood = r["id"], r["ood"]
        print(
            f"{r['name']:32s} | {rid['accuracy']*100:5.1f}% | {rid['both_correct']:3d}/{rid['pairs']:<3d} | "
            f"{rid['cue_effect_bits']:+8.3f} | {rood['accuracy']*100:6.1f}% | {rood['both_correct']:3d}/{rood['pairs']:<4d} | "
            f"{rood['cue_effect_bits']:+8.3f}",
            flush=True,
        )
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Run a queue of honey-world JSON experiment configs.")
    p.add_argument("configs", nargs="+", help="Config paths or globs (e.g., configs/arm_*.json)")
    p.add_argument("--out-root", type=Path, default=Path("work/runs"))
    p.add_argument("--force", action="store_true", help="Re-run even if report.json already exists")
    args = p.parse_args()
    paths: list[Path] = []
    for pattern in args.configs:
        matched = sorted(glob.glob(pattern))
        paths.extend(Path(m) for m in (matched if matched else [pattern]))
    run_queue(paths, out_root=args.out_root, force=args.force)


if __name__ == "__main__":
    main()
