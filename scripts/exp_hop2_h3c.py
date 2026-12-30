"""Arm H3c: Prefix-free diverse symbols + code-native Python dict-lookup hop-2 deduction.

Tests whether eliminating shared symbol prefixes (`t*`) and framing 2-hop transitive
deduction as Python dict lookup unlocks true held-out symbol generalization on CPU
for frozen `Qwen/Qwen2.5-Coder-0.5B` + V6 `UpcycledTiledCoder`.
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
# Strictly disjoint, prefix-free symbol pools (no shared prefix like t* vs s*)
TRAIN_SYMS = [
    "ant", "bat", "cat", "dog", "elk", "fox", "gnu", "hen", "ibis", "jay",
    "koi", "lynx", "moth", "newt", "owl", "pug", "quail", "ram", "seal", "toad",
    "urchin", "vole", "wasp", "yak", "zebra", "ash", "birch", "cedar", "elm", "fir",
    "hazel", "ivy", "jute", "kelp", "larch", "maple", "oak", "pine", "reed", "sage",
]
EVAL_SYMS = [
    "amber", "bronze", "cobalt", "denim", "ebony", "flint", "gold", "indigo",
    "jade", "khaki", "lilac", "mauve", "navy", "ochre", "pearl", "quartz",
    "ruby", "slate", "teal", "umber", "violet", "wheat", "zinc", "coral",
]


def _make_example(kind: str, syms: list[str], rng: random.Random) -> tuple[str, str, str]:
    a, b, c, d, x, y, z, w = rng.sample(syms, 8)
    if kind == "forward":
        edges = f'"{a}": "{b}", "{b}": "{c}"'
        expected, hop2 = c, c
    elif kind == "reversed":
        edges = f'"{b}": "{c}", "{a}": "{b}"'
        expected, hop2 = c, c
    elif kind == "distractor":
        edges = f'"{a}": "{b}", "{x}": "{y}", "{b}": "{c}", "{z}": "{w}"'
        expected, hop2 = c, c
    elif kind == "broken":
        edges = f'"{a}": "{b}", "{c}": "{d}"'
        expected, hop2 = "UNKNOWN", "UNKNOWN"
    else:
        raise ValueError(kind)

    prompt = f'graph = {{{edges}}}\n# 2-hop from "{a}":\n'
    target = f'hop1 = "{b}"\nhop2 = "{hop2}"\nans = "{expected}"\n'
    return prompt, target, expected


def build_dataset(n_per_kind: int, syms: list[str], seed: int) -> list[tuple[str, str, str, str]]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n_per_kind):
        for kind in ("forward", "reversed", "distractor", "broken"):
            p, t, exp = _make_example(kind, syms, rng)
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


def evaluate(coder: UpcycledTiledCoder, tok, eval_rows: list[tuple[str, str, str, str]]) -> dict:
    hits: dict[str, list[int]] = {k: [] for k in ("forward", "reversed", "distractor", "broken")}
    samples: dict[str, str] = {}
    for kind, prompt, _target, expected in eval_rows:
        p_ids = tok.encode(prompt, return_tensors="pt")
        coder.reset_memory()
        with torch.no_grad():
            out = coder.trunk.generate(
                p_ids, max_new_tokens=28, do_sample=False, pad_token_id=tok.eos_token_id
            )
        gen = tok.decode(out[0][p_ids.shape[1] :], skip_special_tokens=True)
        pred = ""
        for line in gen.splitlines():
            if line.strip().startswith("ans ="):
                pred = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
        if not pred and "UNKNOWN" in gen:
            pred = "UNKNOWN"
        ok = int(pred == expected)
        hits[kind].append(ok)
        if kind not in samples:
            samples[kind] = f"{prompt.splitlines()[0]} | Q={prompt.splitlines()[1]} => {gen.splitlines()[:3]} (pred={pred!r}, expect={expected!r}, ok={bool(ok)})"
    acc = {k: round(100.0 * sum(v) / max(1, len(v)), 1) for k, v in hits.items()}
    return {"acc": acc, "samples": samples}


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    trunk = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True)
    coder = UpcycledTiledCoder(trunk, tok, device="cpu")

    train_rows = build_dataset(n_per_kind=30, syms=TRAIN_SYMS, seed=7)
    eval_rows = build_dataset(n_per_kind=6, syms=EVAL_SYMS, seed=99)

    print("=== BARE (code-native framing, held-out symbols) ===")
    res_bare = evaluate(coder, tok, eval_rows)
    print(json.dumps(res_bare["acc"]))

    print("\n=== ARM H3c (Prefix-free + Code-Native Dict Lookup, 120 masked steps, lr=5e-5) ===")
    mount_fresh_pack(coder, Path("work/packs/qwen-hop2-h3c-code"), "qwen-hop2-h3c-code")
    t0 = time.perf_counter()
    losses = []
    for step in range(120):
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
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none"
            ).view(labels.shape)
            mask = torch.zeros_like(per_tok)
            mask[:, max(0, p_len - 1) :] = 1.0
            loss = (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
            coder._step_from_loss(loss, lr=5e-5, weight_decay=0.01, quantized_adam=True, grad_clip=1.0)
            losses.append(float(loss.item()))
        finally:
            for pack in coder.packs:
                pack.cache.unpin_and_trim()
            coder.reset_memory()
    dt = time.perf_counter() - t0
    for pack in coder.packs:
        pack.save()
    print(f"  trained 120 steps in {dt:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f}")

    res_c = evaluate(coder, tok, eval_rows)
    print(json.dumps(res_c["acc"]))
    for s in res_c["samples"].values():
        print(" ", s)
    coder.unmount_all()


if __name__ == "__main__":
    main()
