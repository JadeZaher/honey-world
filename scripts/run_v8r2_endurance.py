"""Arm V8-R2: Always-on NativeContinualDaemon 5-domain endurance test with surprise gating, replay, and SIGTERM restart."""
from __future__ import annotations

import json
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from honey_world.text_data import ByteCorpus, decode
from honey_world.tiles.checkpoint import load
from honey_world.tiles.continual import ContinualConfig
from honey_world.tiles.daemon import NativeContinualDaemon
from honey_world.tiles.grow import split_checkpoint
from honey_world.tiles.infer import generate_fast, predict
from honey_world.tiles.train import WINDOW

DOMAINS = ("D1_graphs", "D2_arith", "D3_stories", "D4_py_core", "D5_tests")

PROMPTS = {
    "D1_graphs": "Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:",
    "D2_arith": "Compute: 18 + 16 - 4. Trace:",
    "D3_stories": "Once upon a time on a",
    "D4_py_core": "class ResidentCache:\n    \"\"\"",
    "D5_tests": "def test_",
}


def _split_train_dev(text: str, min_bytes: int = 32768) -> tuple[str, str]:
    raw = text.encode("utf-8", errors="replace")
    assert len(raw) >= min_bytes, f"Domain corpus too small: {len(raw)} bytes < {min_bytes}"
    cut = int(len(raw) * 0.85)
    return raw[:cut].decode("utf-8", errors="replace"), raw[cut:].decode("utf-8", errors="replace")


def _build_domains(repo_root: Path, out_dir: Path) -> dict[str, dict[str, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gi_lines = (repo_root / "work/corpora/gi-circuits-v1/train.txt").read_text(encoding="utf-8", errors="replace").splitlines()

    d1_raw = (repo_root / "work/corpora/gi-hop2-openvocab-v1/train.txt").read_text(encoding="utf-8", errors="replace")[:500_000]
    d2_raw = "\n".join(ln for ln in gi_lines if ln.startswith("Compute:")) + "\n"
    d3_raw = "\n".join(ln for ln in gi_lines if ln.startswith("Once upon a time")) + "\n"

    py_core_files = sorted((repo_root / "src/honey_world/tiles").glob("*.py"))
    d4_train = "\x03\n".join(p.read_text(encoding="utf-8", errors="replace") for p in py_core_files[:-1])
    d4_dev = py_core_files[-1].read_text(encoding="utf-8", errors="replace")

    test_files = sorted((repo_root / "tests").glob("*.py"))
    d5_train = "\x03\n".join(p.read_text(encoding="utf-8", errors="replace") for p in test_files[:-2])
    d5_dev = "\x03\n".join(p.read_text(encoding="utf-8", errors="replace") for p in test_files[-2:])

    specs = {
        "D1_graphs": _split_train_dev(d1_raw),
        "D2_arith": _split_train_dev(d2_raw),
        "D3_stories": _split_train_dev(d3_raw),
        "D4_py_core": (d4_train, d4_dev),
        "D5_tests": (d5_train, d5_dev),
    }
    paths: dict[str, dict[str, Path]] = {}
    for name, (tr, dv) in specs.items():
        tr_b, dv_b = len(tr.encode("utf-8")), len(dv.encode("utf-8"))
        assert tr_b >= 24_000 and dv_b >= 8_000, f"{name}: train={tr_b}, dev={dv_b} too small"
        ext = ".py" if name in ("D4_py_core", "D5_tests") else ".txt"
        tr_p = out_dir / f"{name}_train{ext}"
        dv_p = out_dir / f"{name}_dev{ext}"
        tr_p.write_text(tr, encoding="utf-8")
        dv_p.write_text(dv, encoding="utf-8")
        paths[name] = {"train": tr_p, "dev": dv_p}
    return paths


@torch.no_grad()
def _eval_domain_bpb(model, dev_paths: dict[str, dict[str, Path]], device: torch.device, windows: int = 16) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in DOMAINS:
        raw = np.fromfile(dev_paths[name]["dev"], dtype=np.uint8)
        fits = max(1, len(raw) // WINDOW)
        picks = np.unique(np.linspace(0, max(0, fits - 1), min(windows, fits)).astype(int))
        rows = []
        for idx in picks:
            sl = raw[idx * WINDOW : (idx + 1) * WINDOW]
            if len(sl) < WINDOW:
                sl = np.pad(sl, (0, WINDOW - len(sl)), constant_values=32)
            rows.append(sl)
        x_all = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        tot_loss, tot_tok = 0.0, 0
        for x in torch.chunk(x_all, max(1, (x_all.size(0) + 7) // 8)):
            lg = predict(model, x)
            tot_loss += F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
            tot_tok += x[:, 1:].numel()
        out[name] = round(tot_loss / max(tot_tok, 1) / np.log(2.0), 4)
    return out


def _sample_all(model, max_new: int = 48) -> dict[str, dict[str, str]]:
    samples: dict[str, dict[str, str]] = {}
    for name in DOMAINS:
        p_txt = PROMPTS[name]
        p_b = list(p_txt.encode("utf-8")[-WINDOW:])
        g = decode(generate_fast(model, p_b, max_new=max_new, width=WINDOW, temperature=0.0, top_p=1.0, stop_on_newline=(name in ("D1_graphs", "D2_arith", "D3_stories")), sticky_decode_span=8)).strip()
        n = decode(generate_fast(model, p_b, max_new=max_new, width=WINDOW, temperature=0.8, top_p=0.9, stop_on_newline=(name in ("D1_graphs", "D2_arith", "D3_stories")), sticky_decode_span=8)).strip()
        samples[name] = {"prompt": p_txt, "greedy": g, "nucleus": n}
    return samples


def main() -> None:
    repo_root = Path(".").resolve()
    run_dir = repo_root / "work/runs/tiles-v8-r2-daemon-5dom-k16-s7"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    pages_dir = run_dir / "pages"
    watch_dir = run_dir / "watch"
    state_dir = run_dir / "state"
    dom_dir = run_dir / "domains"
    watch_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    dev_paths = _build_domains(repo_root, dom_dir)

    # Grow V8-O1 (dense-4 muon8) -> 16 sparse routed tiles (chunk=32, k=2, zero-centered bias).
    src_pages = repo_root / "work/runs/tiles-v8-o1-muon8-openvocab-d4-s7/pages"
    split_checkpoint(
        src_pages, pages_dir, factor=4, jitter=1e-3, seed=7,
        cfg_overrides={"chunk_size": 32, "max_active_tiles": 2, "diff_route": True, "aux_free_balance": True},
    )

    device = torch.device("cpu")
    model = load(pages_dir, capacity=8, l2_tiles=16, packed_slab=True)
    model.tile_opt = "muon8"
    model.quantized_adam = True
    model.grad_clip = 1.0
    model.core.to(device)
    model.cache.device = device

    wsd_cfg = ContinualConfig(wsd_warmup=20, wsd_stable=150, wsd_decay=30, wsd_min_lr_ratio=0.2)
    daemon = NativeContinualDaemon(
        model, pages_dir, watch_dir, state_dir, window=WINDOW, batch=8,
        max_replay=512, replay_ratio=0.25, wsd_cfg=wsd_cfg, seed=7,
    )

    matrix: dict[str, dict[str, float]] = {}
    ticks_log: list[dict] = []
    matrix["Day0"] = _eval_domain_bpb(model, dev_paths, device)
    print(f"[Day0] {matrix['Day0']}", flush=True)

    restart_max_diff: float | None = None
    restart_state_ok = False
    probe_x = torch.tensor([list(PROMPTS["D1_graphs"].encode("utf-8"))], dtype=torch.long, device=device)

    for d_idx, name in enumerate(DOMAINS, start=1):
        dst_file = watch_dir / dev_paths[name]["train"].name
        shutil.copy2(dev_paths[name]["train"], dst_file)
        if name == "D3_stories":
            # Mid-domain simulated SIGTERM stop & exact reload restart after 100 attempted steps!
            stop_ctr = {"n": 0}

            def _stop_at_100() -> bool:
                stop_ctr["n"] += 1
                return stop_ctr["n"] > 100

            t1 = daemon.tick(max_steps=200, lr=8e-4, surprise_factor=1.02, stop_check=_stop_at_100)
            ticks_log.append({"stage": f"{name}_pre_sigterm", **t1})
            with torch.no_grad():
                logits_pre = predict(model, probe_x)
            pre_step, pre_ema, pre_seen = daemon.global_step, daemon.ema_bpb, daemon.replay.seen
            del daemon, model

            model = load(pages_dir, capacity=8, l2_tiles=16, packed_slab=True)
            model.tile_opt = "muon8"
            model.quantized_adam = True
            model.grad_clip = 1.0
            model.core.to(device)
            model.cache.device = device
            daemon = NativeContinualDaemon(
                model, pages_dir, watch_dir, state_dir, window=WINDOW, batch=8,
                max_replay=512, replay_ratio=0.25, wsd_cfg=wsd_cfg, seed=7,
            )
            restart_state_ok = (daemon.global_step == pre_step and daemon.ema_bpb == pre_ema and daemon.replay.seen == pre_seen)
            with torch.no_grad():
                logits_post = predict(model, probe_x)
            restart_max_diff = float((logits_pre - logits_post).abs().max().item())
            print(f"[SIGTERM-RESTART] ok={restart_state_ok} max_diff={restart_max_diff:.2e} step={daemon.global_step} replay_seen={daemon.replay.seen}", flush=True)

            rem = max(0, 200 - t1["attempted"])
            t2 = daemon.tick(max_steps=rem, lr=8e-4, surprise_factor=1.02, files_override=[dst_file])
            ticks_log.append({"stage": f"{name}_post_sigterm", **t2})
            print(f"[{name}] pre={t1} post={t2}", flush=True)
        else:
            t_res = daemon.tick(max_steps=200, lr=8e-4, surprise_factor=1.02)
            ticks_log.append({"stage": name, **t_res})
            print(f"[{name}] {t_res}", flush=True)

        matrix[f"After_{name}"] = _eval_domain_bpb(model, dev_paths, device)
        print(f"  bpb={matrix[f'After_{name}']}", flush=True)

    # Extra re-scan tick on familiar D1_graphs to measure steady-state low-surprise skipping.
    familiar_tick = daemon.tick(
        max_steps=100, lr=8e-4, surprise_factor=1.02,
        files_override=[watch_dir / dev_paths["D1_graphs"]["train"].name],
    )
    ticks_log.append({"stage": "D1_rescan", **familiar_tick})
    print(f"[D1_rescan] {familiar_tick}", flush=True)

    samples = _sample_all(model)
    elapsed = round(time.monotonic() - t0, 1)
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    skip_pct = round(100.0 * daemon.total_skipped / max(daemon.total_attempted, 1), 1)

    # Compute per-domain improvement (Day0 -> immediately after domain) and forgetting (after domain -> After_D5).
    improvements: dict[str, float] = {}
    forgetting: dict[str, float] = {}
    for name in DOMAINS:
        d0 = matrix["Day0"][name]
        da = matrix[f"After_{name}"][name]
        df = matrix["After_D5_tests"][name]
        improvements[name] = round(da - d0, 4)
        forgetting[name] = round(df - da, 4)

    result = {
        "elapsed_seconds": elapsed,
        "peak_rss_mib": peak_rss_mib,
        "total_attempted": daemon.total_attempted,
        "total_executed": daemon.global_step,
        "total_skipped": daemon.total_skipped,
        "skip_pct": skip_pct,
        "restart_state_ok": restart_state_ok,
        "restart_max_diff": restart_max_diff,
        "matrix": matrix,
        "improvements_bpb": improvements,
        "forgetting_bpb": forgetting,
        "ticks": ticks_log,
        "samples": samples,
    }
    (run_dir / "v8_r2_endurance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n### Arm V8-R2 5-Domain ContinualDaemon Endurance (`elapsed={elapsed}s`, `peak_rss={peak_rss_mib} MiB`)\n")
    print(f"- **Attempted:** `{daemon.total_attempted}` | **Executed:** `{daemon.global_step}` | **Skipped (surprise gate):** `{daemon.total_skipped}` (**`{skip_pct:.1f}%`** compute saved)")
    print(f"- **Simulated `SIGTERM` Restart:** `state_ok={restart_state_ok}`, `max_diff={restart_max_diff:.2e}`\n")
    print("| Stage | " + " | ".join(DOMAINS) + " |")
    print("| :--- | " + " | ".join("---:" for _ in DOMAINS) + " |")
    for st, row in matrix.items():
        print(f"| `{st}` | " + " | ".join(f"{row[d]:.4f}" for d in DOMAINS) + " |")
    print("\n| Domain | Day0→After (`Δ bpb`) | After→Final Forgetting (`Δ bpb`) |")
    print("| :--- | ---: | ---: |")
    for d in DOMAINS:
        print(f"| `{d}` | {improvements[d]:+.4f} | {forgetting[d]:+.4f} |")
    print("\n#### Verbatim Post-Endurance Samples (After D5)")
    for d in DOMAINS:
        s = samples[d]
        print(f"- **`{d}`** (`{s['prompt']!r}`)")
        print(f"  - greedy: `{s['greedy']!r}`")
        print(f"  - nucleus: `{s['nucleus']!r}`")


if __name__ == "__main__":
    main()
