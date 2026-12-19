"""Config-driven dual inference evaluator (Greedy + Nucleus, incremental wave KV cache, EOS handling, tok/s)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from honey_world.text_data import decode
from honey_world.tiles import step as S
from honey_world.tiles.infer import generate_fast


def run_mode(model: S.TiledModel, prompt_bytes: list[int], n_bytes: int, temperature: float,
             top_p: float, seed: int, stop_on_eos: bool, stop_on_newline: bool = False) -> dict:
    """Run one timed completion via `generate_fast` with clean fast-state reset and live memory commits."""
    if torch.cuda.is_available() and model.core.emb.weight.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emitted = generate_fast(
        model, prompt_bytes, n_bytes, temperature=temperature, top_p=top_p,
        seed=seed, stop_on_eos=stop_on_eos, stop_on_newline=stop_on_newline,
        reset_memory=True, live_memory=True,
    )
    if torch.cuda.is_available() and model.core.emb.weight.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    n_gen = max(len(emitted), 1)
    return {
        "text": decode(emitted),
        "emitted_tokens": len(emitted),
        "seconds": round(elapsed, 3),
        "tok_per_sec": round(n_gen / max(elapsed, 1e-6), 2),
        "ms_per_tok": round(1000.0 * elapsed / n_gen, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Timed dual (greedy + nucleus) inference check.")
    p.add_argument("--pages", required=True, help="Path to checkpoint pages/ directory.")
    p.add_argument("--bytes", type=int, default=320, help="Max completion length in bytes/tokens.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resident", type=int, default=16, help="Eval resident tile budget (16 tiles = 63 MiB VRAM).")
    p.add_argument("--l2-tiles", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stop-on-eos", action="store_true", help="Halt generation cleanly when DOC_END (0x03) is emitted.")
    p.add_argument("--out-json", default="", help="Optional path to save JSON report.")
    args = p.parse_args()

    device = torch.device(args.device)
    model = S.load(Path(args.pages), capacity=args.resident, l2_tiles=args.l2_tiles)
    model.core.to(device)
    model.cache.device = device
    if model.pheromone is not None:
        model.pheromone.to(device)
    if model.delta_pheromone is not None:
        model.delta_pheromone.to(device)

    prompts = [
        ("story", "[FLOWER:F1A_STORY] Once upon a time, a little ", False, False),
        ("deduction", "[FLOWER:F2_DEDUCTION]\ns1 -> s2. s2 -> s3. Q: s1 -> ? Trace: ", True, True),
        ("arithmetic", "[FLOWER:F3_ARITHMETIC]\nCompute (14 + 23) - 5. Steps: ", True, True),
        ("abstention", "[FLOWER:F5_ABSTENTION]\nVault North uses code red. Vault East uses code blue. Q: What is the code of the hidden vault? A: ", True, True),
    ]
    results = []
    for label, prompt, auto_eos, stop_nl in prompts:
        pb = list(prompt.encode("utf-8"))
        use_eos = args.stop_on_eos or auto_eos
        g_rec = run_mode(model, pb, args.bytes, temperature=0.0, top_p=1.0, seed=args.seed, stop_on_eos=use_eos, stop_on_newline=stop_nl)
        n_rec = run_mode(model, pb, args.bytes, temperature=0.8, top_p=0.9, seed=args.seed, stop_on_eos=use_eos, stop_on_newline=stop_nl)
        rec = {"label": label, "prompt": prompt, "max_tokens": args.bytes, "stop_on_eos": use_eos, "greedy": g_rec, "nucleus": n_rec}
        results.append(rec)
        print(f"=== [{label.upper()}] PROMPT: {prompt}")
        print(f"[GREEDY  {g_rec['emitted_tokens']} tok | {g_rec['seconds']}s | {g_rec['tok_per_sec']} tok/s | {g_rec['ms_per_tok']} ms/tok]\n{g_rec['text']}\n")
        print(f"[NUCLEUS {n_rec['emitted_tokens']} tok | {n_rec['seconds']}s | {n_rec['tok_per_sec']} tok/s | {n_rec['ms_per_tok']} ms/tok]\n{n_rec['text']}\n")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
