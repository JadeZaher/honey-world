"""Falsifiable H1 vs H2 hop-2 transitive deduction benchmark on CPU.

Compares:
  - BARE: frozen Qwen/Qwen2.5-Coder-0.5B trunk (0 updates)
  - H1:   curriculum (forward + reversed + distractor + broken-link UNKNOWN), 1x CE
  - H2:   identical H1 curriculum + 4x CE weight on answer/UNKNOWN tokens

All evaluations use strictly held-out symbol IDs (never seen during training).
"""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from honey_world.tiles.upcycle import UpcycledTiledCoder, UpcyclePackConfig

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"
TRAIN_SYMS = [f"t{i}" for i in range(1, 25)]
EVAL_SYMS = [f"s{i}" for i in range(101, 141)]


def _make_example(kind: str, syms: list[str], rng: random.Random) -> tuple[str, str]:
    a, b, c, d, x, y, z, w = rng.sample(syms, 8)
    if kind == "forward":
        prompt = f"Facts: {a}->{b}. {b}->{c}. Q: {a}? A:"
        target = f" {a}->{b}->{c}. ANS: {c}"
    elif kind == "reversed":
        prompt = f"Facts: {b}->{c}. {a}->{b}. Q: {a}? A:"
        target = f" {a}->{b}->{c}. ANS: {c}"
    elif kind == "distractor":
        prompt = f"Facts: {a}->{b}. {x}->{y}. {b}->{c}. {z}->{w}. Q: {a}? A:"
        target = f" {a}->{b}->{c}. ANS: {c}"
    elif kind == "broken":
        prompt = f"Facts: {a}->{b}. {c}->{d}. Q: {a}? A:"
        target = f" UNKNOWN"
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return prompt, target


def build_dataset(n_per_kind: int, syms: list[str], seed: int) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str, str]] = []
    for _ in range(n_per_kind):
        for kind in ("forward", "reversed", "distractor", "broken"):
            p, t = _make_example(kind, syms, rng)
            rows.append((kind, p, t))
    rng.shuffle(rows)
    return rows


def mount_fresh_pack(coder: UpcycledTiledCoder, pack_dir: Path, name: str) -> None:
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    cfg = UpcyclePackConfig(
        name=name,
        base_model=MODEL_ID,
        d_model=coder.trunk.config.hidden_size,
        d_ff=256,
        hook_layers=(20, 21, 22, 23),
        tiles_per_layer=4,
        top_k=2,
        mem_rank=32,
        attn_lora_rank=16,
        use_product_key=True,
        slab_bits=8,
    )
    (pack_dir / "manifest.json").write_text(json.dumps(asdict(cfg), indent=2))
    coder.mount_pack(pack_dir, resident_tiles=8, l2_tiles=16)


def train_arm(
    coder: UpcycledTiledCoder,
    tok,
    train_rows: list[tuple[str, str, str]],
    ans_weight: float,
    steps: int = 40,
    lr: float = 1e-4,
) -> float:
    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(steps):
        _kind, prompt, target = train_rows[step % len(train_rows)]
        p_ids = tok.encode(prompt, return_tensors="pt")
        t_ids = tok.encode(target, return_tensors="pt")
        ids = torch.cat([p_ids, t_ids], dim=1)
        p_len = p_ids.shape[1]

        coder.reset_memory()
        for pack in coder.packs:
            pack.cache.begin_training_pin()
        try:
            out = coder.trunk(input_ids=ids)
            logits = out.logits[:, :-1, :]
            labels = ids[:, 1:]
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="none",
            ).view(labels.shape)

            weights = torch.ones_like(per_tok)
            if ans_weight > 1.0:
                # Upweight only the target answer span (after prompt)
                weights[:, max(0, p_len - 1) :] = ans_weight
            loss = (per_tok * weights).sum() / weights.sum()
            coder._step_from_loss(loss, lr=lr, weight_decay=0.01, quantized_adam=True, grad_clip=1.0)
            losses.append(float(loss.item()))
        finally:
            for pack in coder.packs:
                pack.cache.unpin_and_trim()
            coder.reset_memory()
    dt = time.perf_counter() - t0
    for pack in coder.packs:
        pack.save()
    print(f"  trained {steps} steps (ans_weight={ans_weight}) in {dt:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    return losses[-1]


def evaluate(coder: UpcycledTiledCoder, tok, eval_rows: list[tuple[str, str, str]]) -> dict:
    hits: dict[str, list[int]] = {k: [] for k in ("forward", "reversed", "distractor", "broken")}
    samples: dict[str, str] = {}
    for kind, prompt, target in eval_rows:
        p_ids = tok.encode(prompt, return_tensors="pt")
        coder.reset_memory()
        with torch.no_grad():
            out = coder.trunk.generate(
                p_ids,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0][p_ids.shape[1] :], skip_special_tokens=True)
        expected = target.split("ANS:")[-1].strip() if "ANS:" in target else "UNKNOWN"
        ok = int(expected in gen)
        hits[kind].append(ok)
        if kind not in samples:
            samples[kind] = f"{prompt} => {gen!r} (expect={expected!r}, ok={bool(ok)})"
    acc = {k: round(100.0 * sum(v) / max(1, len(v)), 1) for k, v in hits.items()}
    return {"acc": acc, "samples": samples}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    trunk = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True)
    coder = UpcycledTiledCoder(trunk, tok, device="cpu")

    train_rows = build_dataset(n_per_kind=20, syms=TRAIN_SYMS, seed=7)
    eval_rows = build_dataset(n_per_kind=6, syms=EVAL_SYMS, seed=99)

    print("=== BARE BASELINE (held-out symbols) ===")
    res_bare = evaluate(coder, tok, eval_rows)
    print(json.dumps(res_bare["acc"]))
    for s in res_bare["samples"].values():
        print(" ", s)

    print("\n=== ARM H1 (1x uniform CE) ===")
    mount_fresh_pack(coder, Path("work/packs/qwen-hop2-h1"), "qwen-hop2-h1")
    train_arm(coder, tok, train_rows, ans_weight=1.0, steps=40, lr=1e-4)
    res_h1 = evaluate(coder, tok, eval_rows)
    print(json.dumps(res_h1["acc"]))
    for s in res_h1["samples"].values():
        print(" ", s)
    coder.unmount_all()

    print("\n=== ARM H2 (4x answer-token CE) ===")
    mount_fresh_pack(coder, Path("work/packs/qwen-hop2-h2"), "qwen-hop2-h2")
    train_arm(coder, tok, train_rows, ans_weight=4.0, steps=40, lr=1e-4)
    res_h2 = evaluate(coder, tok, eval_rows)
    print(json.dumps(res_h2["acc"]))
    for s in res_h2["samples"].values():
        print(" ", s)
    coder.unmount_all()


if __name__ == "__main__":
    main()
