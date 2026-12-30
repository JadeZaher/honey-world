"""Falsifiable H3 hop-2 transitive deduction benchmark on CPU (prompt-masked CE).

Tests two non-copying target formats with prompt-token loss masked to 0:
  - H3a (Direct Answer):   `Facts: ... Q: a? ANS:` -> ` c\n` or ` UNKNOWN\n`
  - H3b (2-Step Lookup):   `Facts: ... Q: a? ANS:` -> ` hop1=b; hop2=c; out=c\n` or ` hop1=b; hop2=NONE; out=UNKNOWN\n`

All evaluations use strictly held-out symbol IDs (s101..s140) never seen in training (t1..t24).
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
TRAIN_SYMS = [f"t{i}" for i in range(1, 30)]
EVAL_SYMS = [f"s{i}" for i in range(101, 145)]


def _make_example(kind: str, mode: str, syms: list[str], rng: random.Random) -> tuple[str, str, str]:
    a, b, c, d, x, y, z, w = rng.sample(syms, 8)
    if kind == "forward":
        prompt = f"Facts: {a}->{b}. {b}->{c}. Q: {a}? ANS:"
        expected = c
        hop2 = c
    elif kind == "reversed":
        prompt = f"Facts: {b}->{c}. {a}->{b}. Q: {a}? ANS:"
        expected = c
        hop2 = c
    elif kind == "distractor":
        prompt = f"Facts: {a}->{b}. {x}->{y}. {b}->{c}. {z}->{w}. Q: {a}? ANS:"
        expected = c
        hop2 = c
    elif kind == "broken":
        prompt = f"Facts: {a}->{b}. {c}->{d}. Q: {a}? ANS:"
        expected = "UNKNOWN"
        hop2 = "NONE"
    else:
        raise ValueError(f"Unknown kind: {kind}")

    if mode == "direct":
        target = f" {expected}\n"
    elif mode == "scratchpad":
        target = f" hop1={b}; hop2={hop2}; out={expected}\n"
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return prompt, target, expected


def build_dataset(n_per_kind: int, mode: str, syms: list[str], seed: int) -> list[tuple[str, str, str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str, str, str]] = []
    for _ in range(n_per_kind):
        for kind in ("forward", "reversed", "distractor", "broken"):
            p, t, exp = _make_example(kind, mode, syms, rng)
            rows.append((kind, p, t, exp))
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


def train_masked(
    coder: UpcycledTiledCoder,
    tok,
    train_rows: list[tuple[str, str, str, str]],
    steps: int = 120,
    lr: float = 1e-4,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(steps):
        _kind, prompt, target, _exp = train_rows[step % len(train_rows)]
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

            # Prompt-masked CE: 0 on prompt tokens, 1 strictly on answer tokens
            mask = torch.zeros_like(per_tok)
            mask[:, max(0, p_len - 1) :] = 1.0
            loss = (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
            coder._step_from_loss(loss, lr=lr, weight_decay=0.01, quantized_adam=True, grad_clip=1.0)
            losses.append(float(loss.item()))
        finally:
            for pack in coder.packs:
                pack.cache.unpin_and_trim()
            coder.reset_memory()
    dt = time.perf_counter() - t0
    for pack in coder.packs:
        pack.save()
    print(f"  trained {steps} masked steps in {dt:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    return losses[0], losses[-1], dt


def evaluate(coder: UpcycledTiledCoder, tok, eval_rows: list[tuple[str, str, str, str]], max_new: int) -> dict:
    hits: dict[str, list[int]] = {k: [] for k in ("forward", "reversed", "distractor", "broken")}
    samples: dict[str, str] = {}
    for kind, prompt, _target, expected in eval_rows:
        p_ids = tok.encode(prompt, return_tensors="pt")
        coder.reset_memory()
        with torch.no_grad():
            out = coder.trunk.generate(
                p_ids,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0][p_ids.shape[1] :], skip_special_tokens=True).split("\n")[0]
        if "out=" in gen:
            pred = gen.split("out=")[-1].strip().split()[0] if gen.split("out=")[-1].strip() else ""
        else:
            pred = gen.strip().split()[0] if gen.strip() else ""
        ok = int(pred == expected)
        hits[kind].append(ok)
        if kind not in samples:
            samples[kind] = f"{prompt} => {gen!r} (pred={pred!r}, expect={expected!r}, ok={bool(ok)})"
    acc = {k: round(100.0 * sum(v) / max(1, len(v)), 1) for k, v in hits.items()}
    return {"acc": acc, "samples": samples}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    trunk = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True)
    coder = UpcycledTiledCoder(trunk, tok, device="cpu")

    print("=== ARM H3a (Prompt-Masked Direct Answer, 120 steps) ===")
    train_a = build_dataset(n_per_kind=30, mode="direct", syms=TRAIN_SYMS, seed=7)
    eval_a = build_dataset(n_per_kind=6, mode="direct", syms=EVAL_SYMS, seed=99)
    mount_fresh_pack(coder, Path("work/packs/qwen-hop2-h3a-direct"), "qwen-hop2-h3a-direct")
    train_masked(coder, tok, train_a, steps=120, lr=1e-4)
    res_a = evaluate(coder, tok, eval_a, max_new=10)
    print(json.dumps(res_a["acc"]))
    for s in res_a["samples"].values():
        print(" ", s)
    coder.unmount_all()

    print("\n=== ARM H3b (Prompt-Masked 2-Step Lookup Scratchpad, 120 steps) ===")
    train_b = build_dataset(n_per_kind=30, mode="scratchpad", syms=TRAIN_SYMS, seed=7)
    eval_b = build_dataset(n_per_kind=6, mode="scratchpad", syms=EVAL_SYMS, seed=99)
    mount_fresh_pack(coder, Path("work/packs/qwen-hop2-h3b-scratchpad"), "qwen-hop2-h3b-scratchpad")
    train_masked(coder, tok, train_b, steps=120, lr=1e-4)
    res_b = evaluate(coder, tok, eval_b, max_new=24)
    print(json.dumps(res_b["acc"]))
    for s in res_b["samples"].values():
        print(" ", s)
    coder.unmount_all()


if __name__ == "__main__":
    main()
