"""Config-driven dual inference evaluator (Greedy + Nucleus, longer completions, timing)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from honey_world.text_data import decode
from honey_world.tiles import step as S


def sample_nucleus(model: S.TiledModel, prompt_bytes: list[int], n_bytes: int,
                   temperature: float = 0.8, top_p: float = 0.9, seed: int = 7,
                   device: torch.device = torch.device("cuda")) -> tuple[str, float]:
    g = torch.Generator(device=device).manual_seed(seed)
    seq = list(prompt_bytes)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_bytes):
            x = torch.tensor([seq[-256:]], dtype=torch.long, device=device)
            logits = S.predict(model, x)[0, -1] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            sp[cs - sp > top_p] = 0.0
            sp /= sp.sum()
            nxt = int(si[torch.multinomial(sp, 1, generator=g)].item())
            seq.append(nxt)
    elapsed = time.perf_counter() - t0
    return decode(seq[len(prompt_bytes):]), elapsed


def main() -> None:
    p = argparse.ArgumentParser(description="Timed dual (greedy + nucleus) inference check.")
    p.add_argument("--pages", required=True, help="Path to checkpoint pages/ directory.")
    p.add_argument("--bytes", type=int, default=320, help="Completion length in bytes.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--l2-tiles", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-json", default="", help="Optional path to save JSON report.")
    args = p.parse_args()

    device = torch.device(args.device)
    model = S.load(Path(args.pages), capacity=2, l2_tiles=args.l2_tiles)
    model.core.to(device)
    model.cache.device = device

    prompts = [
        "Once upon a time, a little ",
        "[FLOWER:F2_DEDUCTION] s1 -> s2. s2 -> s3. Q: s1 -> ? A: ",
        "[FLOWER:F3_ARITH] 14 + 23 = ",
        "[FLOWER:F5_ABSTAIN] Q: What is the secret code of the hidden vault? A: ",
    ]
    results = []
    for prompt in prompts:
        pb = list(prompt.encode("utf-8"))
        t0 = time.perf_counter()
        g_out = decode(S.greedy(model, pb, args.bytes))
        g_sec = time.perf_counter() - t0
        n_out, n_sec = sample_nucleus(model, pb, args.bytes, temperature=0.8, top_p=0.9, seed=args.seed, device=device)
        rec = {
            "prompt": prompt,
            "tokens": args.bytes,
            "greedy": {
                "text": g_out,
                "seconds": round(g_sec, 3),
                "tok_per_sec": round(args.bytes / max(g_sec, 1e-6), 2),
                "ms_per_tok": round(1000.0 * g_sec / max(args.bytes, 1), 2),
            },
            "nucleus": {
                "text": n_out,
                "seconds": round(n_sec, 3),
                "tok_per_sec": round(args.bytes / max(n_sec, 1e-6), 2),
                "ms_per_tok": round(1000.0 * n_sec / max(args.bytes, 1), 2),
            },
        }
        results.append(rec)
        print(f"=== PROMPT: {prompt}")
        print(f"[GREEDY  {rec['greedy']['seconds']}s | {rec['greedy']['tok_per_sec']} tok/s | {rec['greedy']['ms_per_tok']} ms/tok]\n{g_out}\n")
        print(f"[NUCLEUS {rec['nucleus']['seconds']}s | {rec['nucleus']['tok_per_sec']} tok/s | {rec['nucleus']['ms_per_tok']} ms/tok]\n{n_out}\n")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
