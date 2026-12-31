"""Evaluate Arm V8-M2: UNMOUNTED base vs MOUNTED Python Specialist Pack on Python dev_bpb, code probes, and base forgetting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from eval_ground_up_probes import evaluate as eval_gi
from honey_world.hardware import detect_hardware
from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.infer import generate_fast, predict
from honey_world.tiles.specialist import mount_specialist_pack, unmount_specialist_pack
from honey_world.tiles.train import WINDOW, dev_bits


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_py_probes(model, probes: list[dict], max_new: int = 72) -> list[dict]:
    out: list[dict] = []
    for item in probes:
        p_bytes = list(item["prompt"].encode("utf-8")[-WINDOW:])
        g_ids = generate_fast(model, p_bytes, max_new=max_new, width=WINDOW, temperature=0.0, top_p=1.0, stop_on_newline=False, sticky_decode_span=8)
        n_ids = generate_fast(model, p_bytes, max_new=max_new, width=WINDOW, temperature=0.8, top_p=0.9, stop_on_newline=False, sticky_decode_span=8)
        out.append({
            "name": item["name"],
            "prompt": item["prompt"],
            "greedy": decode(g_ids),
            "nucleus": decode(n_ids),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate unmounted base vs mounted specialist tile pack (Arm V8-M2).")
    p.add_argument("--base-run", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--py-corpus", type=Path, default=Path("work/corpora/honey-world-python-v1/train.txt"))
    p.add_argument("--py-probes", type=Path, default=Path("work/corpora/honey-world-python-v1/py_probes.json"))
    p.add_argument("--gi-corpus", type=Path, default=Path("work/corpora/gi-circuits-v1/train.txt"))
    p.add_argument("--gi-probes", type=Path, default=Path("work/corpora/gi-circuits-v1/probes.json"))
    p.add_argument("--resident", type=int, default=8)
    p.add_argument("--l2-tiles", type=int, default=24)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    hw = detect_hardware(preferred_device=args.device)
    device = torch.device(hw.device)
    py_corpus = ByteCorpus.from_path(str(args.py_corpus), WINDOW, 0.02)
    py_probes = json.loads(args.py_probes.read_text(encoding="utf-8"))["probes"]

    base_pages = args.base_run / "pages"
    base_core_sha = _sha256(base_pages / "core.pt")
    base_slab_sha = _sha256(base_pages / "tiles.slab")

    # 1. Measure Python dev_bpb + verbatim samples UNMOUNTED vs MOUNTED + bit-exact unmount toggle.
    model = load(base_pages, capacity=args.resident, l2_tiles=args.l2_tiles, packed_slab=True)
    model.core.to(device)
    model.cache.device = device
    py_bpb_base = round(dev_bits(model, py_corpus, device), 4)
    py_samples_base = _sample_py_probes(model, py_probes[:4], max_new=64)
    test_x = torch.tensor([list(b"Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:")], dtype=torch.long, device=device)
    with torch.no_grad():
        logits_pre = predict(model, test_x)

    mount_specialist_pack(model, args.pack, freeze_base=True)
    py_bpb_mounted = round(dev_bits(model, py_corpus, device), 4)
    py_samples_mounted = _sample_py_probes(model, py_probes, max_new=72)
    unmount_specialist_pack(model, save=False)
    with torch.no_grad():
        logits_post = predict(model, test_x)
    unmount_max_diff = float((logits_pre - logits_post).abs().max().item())

    # 2. Full gi-circuits-v1 probes: UNMOUNTED base vs CO-MOUNTED (base + Python specialist pack).
    gi_base = eval_gi(
        args.base_run, args.gi_probes, args.gi_corpus, device,
        resident=args.resident, l2_tiles=args.l2_tiles, tool_calc=True, mount_pack=None,
    )
    gi_mounted = eval_gi(
        args.base_run, args.gi_probes, args.gi_corpus, device,
        resident=args.resident, l2_tiles=args.l2_tiles, tool_calc=True, mount_pack=args.pack,
    )

    result = {
        "base_run": str(args.base_run),
        "pack": str(args.pack),
        "base_core_sha256": base_core_sha,
        "base_slab_sha256": base_slab_sha,
        "unmount_max_diff": unmount_max_diff,
        "python_dev_bpb_base": py_bpb_base,
        "python_dev_bpb_mounted": py_bpb_mounted,
        "python_dev_bpb_delta": round(py_bpb_mounted - py_bpb_base, 4),
        "gi_dev_bpb_base": gi_base["dev_bpb"],
        "gi_dev_bpb_mounted": gi_mounted["dev_bpb"],
        "gi_summary_base": gi_base["summary"],
        "gi_summary_mounted": gi_mounted["summary"],
        "gi_samples_mounted": gi_mounted["samples"],
        "py_samples_base": py_samples_base,
        "py_samples_mounted": py_samples_mounted,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "v8_m2_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"### Arm V8-M2 Specialist Eval: `{args.pack.name}` on `{args.base_run.name}`\n")
    print(f"- **Python `dev_bpb`:** base=`{py_bpb_base:.4f}` -> mounted=`{py_bpb_mounted:.4f}` (**delta=`{py_bpb_mounted - py_bpb_base:+.4f}`**)")
    print(f"- **GI `dev_bpb`:** base=`{gi_base['dev_bpb']:.4f}` -> mounted=`{gi_mounted['dev_bpb']:.4f}` (**delta=`{gi_mounted['dev_bpb'] - gi_base['dev_bpb']:+.4f}`**)")
    print(f"- **Instant Unmount Toggle `max_diff`:** `{unmount_max_diff:.2e}`\n")
    print("| GI Category | Base EM (%) | Co-Mounted EM (%) | Delta (pp) |")
    print("| :--- | ---: | ---: | ---: |")
    for cat in gi_base["summary"]:
        b_pct = gi_base["summary"][cat]["exact_match_pct"]
        m_pct = gi_mounted["summary"][cat]["exact_match_pct"]
        print(f"| `{cat}` | {b_pct:.1f}% | {m_pct:.1f}% | {m_pct - b_pct:+.1f} |")
    print("\n#### Verbatim Python Completions (Co-Mounted Specialist Pack)")
    for s in py_samples_mounted:
        print(f"- **`{s['name']}`** (`{s['prompt']!r}`)")
        print(f"  - greedy (T=0.0): `{s['greedy']!r}`")
        print(f"  - nucleus (T=0.8, p=0.9): `{s['nucleus']!r}`")


if __name__ == "__main__":
    main()
