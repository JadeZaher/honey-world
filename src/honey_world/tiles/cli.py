"""Personal Coding & Multi-Pack CLI for Honey-World: hot-swap specialist packs, complete code, and run verifier-gated learning."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

from ..hardware import detect_hardware
from ..text_data import decode
from . import step as S
from .infer import generate_fast
from .specialist import mount_specialist_pack, save_specialist_pack, spawn_specialist_pack, unmount_specialist_pack
from .train import train


def cmd_packs(packs_dir: Path) -> None:
    if not packs_dir.exists():
        print(json.dumps({"packs": []}, indent=2))
        return
    rows = []
    for sub in sorted(packs_dir.iterdir()):
        mf = sub / "manifest.json"
        if mf.is_file():
            meta = json.loads(mf.read_text(encoding="utf-8"))
            slab = sub / "tiles.slab"
            meta["slab_kib"] = round(slab.stat().st_size / 1024.0, 1) if slab.exists() else 0.0
            meta["path"] = str(sub)
            rows.append(meta)
    print(json.dumps({"packs": rows}, indent=2))


def cmd_complete(base_pages: Path, pack: Path | None, prompt: str, max_new: int, temperature: float,
                 top_p: float, sticky: int, device: str) -> None:
    hw = detect_hardware(preferred_device=device)
    dev = torch.device(hw.device)
    model = S.load(base_pages, capacity=hw.recommended_resident, l2_tiles=hw.recommended_l2_tiles, packed_slab=True)
    model.core.to(dev)
    model.cache.device = dev
    if pack is not None:
        mount_specialist_pack(model, pack, freeze_base=True)
    t0 = time.monotonic()
    out = generate_fast(model, list(prompt.encode("utf-8")), max_new=max_new, width=256,
                        temperature=temperature, top_p=top_p, sticky_decode_span=sticky)
    dt = max(time.monotonic() - t0, 1e-6)
    if pack is not None:
        unmount_specialist_pack(model, save=False)
    print(f"[{hw.device} | {len(out) / dt:.1f} tok/s | sticky={sticky} | pack={pack.name if pack else 'none'}]")
    print(prompt + decode(out))


def cmd_learn(base_pages: Path, pack: Path, corpus: Path, test_cmd: str | None, steps: int, lr: float,
              tiles: int, device: str) -> None:
    if test_cmd:
        res = subprocess.run(test_cmd, shell=True, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[verifier-gate] '{test_cmd}' failed (exit {res.returncode}); skipping specialist update.")
            return
        print(f"[verifier-gate] '{test_cmd}' passed (exit 0); updating specialist pack '{pack.name}'.")
    if not (pack / "manifest.json").exists():
        spawn_specialist_pack(base_pages, pack, name=pack.name, n_specialist_tiles=tiles)
    hw = detect_hardware(preferred_device=device)
    rec = torch.load(base_pages / "core.pt", map_location="cpu", weights_only=True)
    from .model import TilesConfig
    cfg = TilesConfig(**{k: rec["cfg"][k] for k in TilesConfig.__dataclass_fields__ if k in rec["cfg"]})
    report = train(
        cfg, str(corpus), steps=steps, batch=hw.recommended_batch, resident=hw.recommended_resident,
        lr=lr, seed=7, device=torch.device(hw.device), root=base_pages, eval_every=max(1, steps),
        sample_bytes=80, l2_tiles=hw.recommended_l2_tiles, resume=True, packed_slab=True,
        quantized_adam=True, mount_pack=pack, freeze_base=True, grad_clip=1.0,
    )
    print(json.dumps({"pack": str(pack), "best_dev_bpb": report.get("best_dev_bpb"), "steps": steps}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Honey-World personal multi-pack coding CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("packs", help="List available specialist tile packs.")
    ls.add_argument("--dir", type=Path, default=Path("work/packs"))

    cp = sub.add_parser("complete", help="Generate completion with optional hot-swapped specialist pack.")
    cp.add_argument("--base", type=Path, required=True)
    cp.add_argument("--pack", type=Path, default=None)
    cp.add_argument("--prompt", required=True)
    cp.add_argument("--max-new", type=int, default=120)
    cp.add_argument("--temperature", type=float, default=0.7)
    cp.add_argument("--top-p", type=float, default=0.9)
    cp.add_argument("--sticky", type=int, default=16)
    cp.add_argument("--device", default="auto")

    lrn = sub.add_parser("learn", help="Verifier-gated continual training of a specialist pack (freeze_base=True).")
    lrn.add_argument("--base", type=Path, required=True)
    lrn.add_argument("--pack", type=Path, required=True)
    lrn.add_argument("--corpus", type=Path, required=True)
    lrn.add_argument("--test-cmd", default=None, help="Optional shell verifier (e.g. 'pytest -q') gating updates.")
    lrn.add_argument("--steps", type=int, default=50)
    lrn.add_argument("--lr", type=float, default=1e-3)
    lrn.add_argument("--tiles", type=int, default=8)
    lrn.add_argument("--device", default="auto")

    args = p.parse_args()
    if args.cmd == "packs":
        cmd_packs(args.dir)
    elif args.cmd == "complete":
        cmd_complete(args.base, args.pack, args.prompt, args.max_new, args.temperature, args.top_p, args.sticky, args.device)
    elif args.cmd == "learn":
        cmd_learn(args.base, args.pack, args.corpus, args.test_cmd, args.steps, args.lr, args.tiles, args.device)


if __name__ == "__main__":
    main()
