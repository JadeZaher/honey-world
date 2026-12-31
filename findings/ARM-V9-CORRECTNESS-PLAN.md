# Arm V9 Research Program Plan — Correctness-First Frontier Program

**Date:** 2026-12-31  
**User Directive:** Shift priority away from further compression/kernel efficiency improvements and push aggressively for **exact correctness** across multi-hop generalization, cross-window recall, long-context copying, local verifier-grounded coding, and unified sparse scaling.  
**Predecessor:** `V8` Frontier Continual Tiled Program (`8/8` arms complete through commit `7890095`, summary in [program-brief-2026-12-31.html](program-brief-2026-12-31.html)).

---

## Invariant Architectural Contract (Non-Negotiable Across Every V9 Arm)

1. **Bounded Training & Bounded Inference:** Every heavy run executes under `honey_world.bounded --device cpu --max-memory-mib 1536` with constant L1 tile residency (`resident` fixed while total `n_tiles` scales) and disk-backed `PackedSlabStore`.
2. **Full-Precision Weights During Correctness Runs:** Training uses **`--slab-bits 0`** (full FP32 tile weights — zero lossy INT4/INT8 weight quantization tax while pushing exact-match ceilings). Optimizer state uses `muon8` (proven faster, cleaner, and higher-accuracy than `adam8` on `V8-O1` and `V8-D1`).
3. **Trained Routing & Native Tile Primitives:** `diff_route=True` + DeepSeek-V3 `aux_free_balance=True` (scaling to exact $O(\sqrt{K})$ `ProductKeyTileRouter`), SwiGLU FFN, cross-head `self.o`, QK-RMSNorm, ALiBi, and zero-centered per-wave `router_bias`.
4. **Step-Exact Atomic Checkpoints:** `core.pt` + `train_state.pt` + `tiles.slab` flushed atomically via `.tmp` + `os.replace()` (`SIGTERM`-safe).
5. **Strict Zero-Overlap Evaluation & Paired Verbatim Logging:** Every completed arm runs disjoint-vocabulary probes (`overlap = 0`), logs full paired **greedy (`T=0.0`)** + **nucleus (`T=0.8, p=0.9`)** verbatim outputs into `findings/INFERENCE-LOG.md` and syncs `findings/textbook.html`, pushed frequently to `origin/main`.

---

## 6 Ordered Correctness-First Arms

### Arm `V9-C1` — True Variable-Hop Ouro Generalization (`1..4` Hops → Unseen `HOP5-ZEROSHOT` & `HOP6-ZEROSHOT`)
- **Root Cause Fixed:** `V8-D1` nailed `HOP3-FWD 95.8% / REV 91.7%` and correctly traced hops 1–3 on unseen 4-hop prompts (`dodinad->pagipod->t5ay->dal. ANS: dal`), stopping only due to its `<=3`-hop counting prior.
- **Design:**
  - Corpus (`scripts/build_gi_varhop_openvocab.py` → `work/corpora/gi-varhop-openvocab-v1`): `36,000` balanced lines across `1-hop (15%)`, `2-hop (25%)`, `3-hop (25%)`, `4-hop (25%)` (forward, shuffled/reversed, and distractor-padded) where valid chains chase until the unique terminal node `u` with zero outgoing edge, plus `BRK-ABSENT (10%)` where the queried start symbol has NO outgoing edge (`->NONE. ANS: UNKNOWN`). Strictly disjoint symbols (`0` overlap vs `varhop_probes.json`) and strictly unseen `HOP5-ZEROSHOT` & `HOP6-ZEROSHOT` probes (all lines `<= 240` bytes inside `WINDOW=256`).
  - Model: Ouro `w2×T4` + `muon8` (`--tiles 2 --waves 2 --visits 1 --stage3-delib 4 --ouro-delib --ouro-beta 0.05 --tile-opt muon8 --steps 3600`, `lr=1.5e-3`, WSD `50 / 3050 / 500`, `min_lr_ratio=0.1`).
  - Eval (`scripts/eval_varhop_probes.py`): `max_new=96`, all 9 probe categories + fixed-depth ablation `T ∈ {1, 2, 3, 4, 5, 6}` on `HOP2`, `HOP4-FWD`, `HOP5-ZEROSHOT`, `HOP6-ZEROSHOT`.
- **Pass Gate:** `HOP1–HOP4 >= 90%`, `BRK-ABSENT >= 95%`, and strictly unseen **`HOP5-ZEROSHOT >= 50%`** (plus non-zero `HOP6-ZEROSHOT`) via terminal-node detection.

### Arm `V9-C2` — High-Correctness Cross-Window Recall (`Titans-MAC` Surprise-Momentum + Contiguous Entity Writes + `muon8`)
- **Root Cause Fixed:** `V8-M1d` achieved `WARM=0.2570 << SHUF=0.7392 << ZERO=4.9877 bpb` (`19.4×`), yet only `28.1%` EM because it used `adam8` (not `muon8`) and raw per-byte `topk` salience clipped repeated entity characters inside `hen->crow. crow->larch.`.
- **Design:** Upgrade `src/honey_world/tiles/episodic.py` + `train.py` with `--episodic-momentum` (causal surprise momentum $U_t = \eta U_{t-1} + s_t$ so contiguous multi-byte entity spans write intact) and `M=128` slots/wave (`256 KiB` RAM). Train with `muon8` (`dense-4` then `4 → 16` sparse mitosis) on `gi-xwin-hop2-v1`.
- **Pass Gate:** Cross-window exact match jumps from `28.1%` (`V8-M1d`) to **`>= 75%` EM** (`XWIN-FWD >= 80%`, `XWIN-REV >= 70%`, `XWIN-DIST >= 60%`, `XWIN-BRK >= 85%`) with `WARM < 0.15 << SHUF`.

### Arm `V9-C3` — Long-Context (`1,024B`) Exact Multi-Hop Copying
- **Root Cause Fixed:** `V8-C1` compressed `3.4:1` (`-0.77 bpb`), yet scored `0.0%` byte-exact copy under mean-pooling.
- **Design:** Evaluate `4×256B` streaming `Titans-MAC (M=128, momentum=0.7) + muon8` AND `H-Net` + raw-byte `EpisodicMemoryBank` K/V bypass on `gi-longctx-hop2-v1` (`SHORT`, `DIST16` 395B, `DIST24` 559B, `BRK16`).
- **Pass Gate:** Flip `V8-C1`'s `0.0%` on `DIST16` / `DIST24` to **`>= 65%` exact match** (`SHORT >= 95%`, `BRK16 >= 85%`).

### Arm `V9-C4` — Stage-4 Constitutional Verifier RLVR / Local GRPO (`src/honey_world/tiles/rlvr.py`)
- **Root Cause Fixed:** Passive next-byte CE plateaued on `V8-R1` (`BUG-FIX 54.2%`, `REPO-FIM 0.0% exact / 62.5% AST`) and subtle multi-hop errors.
- **Design:** Native `TiledModel` zero-critic local GRPO (`G=4` rollouts/prompt, deterministic local verifiers: `ast.parse` + Python execution check, exact deduction solver, `[calc:...]` verifier; reusing `group_advantage()` from `src/honey_world/verifiers.py`, anchored by CE regularizer, updated with `muon8`), scaling `V8-R1` to `16` sparse tiles.
- **Pass Gate:** Beats matched CE-only control by **`>= +15 pp`** on held-out `BUG-FIX` (`>= 75%` exact) and unlocks **`>= 20%` exact / `>= 85%` AST-valid** on held-out `REPO-FIM`.

### Arm `V9-C5` — Grand Unified High-Correctness V9 Model & Native Full-Precision PKM Scaling (`4 → 16 → 64 → 256`)
- **Design:** Wire `episodic_mem` directly into `hierarchy.py` (Ouro looped waves attend over `Titans-MAC` cross-window banks), implement exact $O(\sqrt{K})$ factored PKM top-$m$ search in `model.py` (`V9-S2`), train native PKM from step 0 with **full FP32 tile slabs (`--slab-bits 0`) + `muon8`**, and grow `4 → 16 → 64 → 256` on a unified multi-skill suite (var-hop + cross-window + `[calc:...]` + Python FIM/bug-fix + stories).
- **Pass Gate:** Single unified checkpoint hits **`HOP2/HOP3 >= 95%`**, **`ARITH-TOOL >= 90%`**, **`BROKEN-UNKNOWN >= 95%`**, **`XWIN EM >= 75%`**, **`SYNTH-FIM >= 85%`**, with monotonic `dev_bpb` descent across mitosis and **zero PKM accuracy drop**.

### Arm `V9-C6` — Formal 2-Seed Certification (`s7, s11`) & Multi-Chunk (`C >= 4`) Continual Correctness Audit
- **Design:** Certify the winning `V9-C5` recipe on 2 independent seeds (`s7, s11`) across in-window multi-hop, 4-chunk (`>1,024B`) cross-window recall, and `NativeContinualDaemon` 5-domain endurance.
- **Pass Gate:** `< 2 pp` retroactive forgetting and high exact match across all 5 domains on both seeds.

---

## Explicitly Deferred Efficiency Items (Behind V9 Correctness Gates)
Per user directive, pure compression/kernel efficiency tracks are parked until V9 correctness gates pass:
- `io_uring` / `O_DIRECT` async NVMe DMA prefetching (`Thesis §8.3.2`)
- Native Rust/C++/SIMD INT4 slab kernels (`V9-S5`)
- Two-temperature optimizer archive eviction (`Thesis §8.3.3`)
- `D5` evidence-stepped 2-bit/trit ternary crystallization (`Roadmap Stage 6`)

---

## Execution Order
1. **`V9-C1`** — Variable-hop Ouro (`1..4` → unseen `HOP5/HOP6-ZEROSHOT`) *(launching now)*
2. **`V9-C2`** — `Titans-MAC` surprise-momentum + `muon8` (`28.1% → >=75%` XWIN EM)
3. **`V9-C3`** — Long-context `1,024B` exact copying (`DIST16/24` `0% → >=65%`)
4. **`V9-C4`** — Stage-4 local GRPO/RLVR verifier loop (`BUG-FIX` & `REPO-FIM`)
5. **`V9-C5`** — Grand Unified V9 (`Ouro + Titans-MAC + muon8 + native FP32 PKM`, `4→256` tiles)
6. **`V9-C6`** — 2-seed (`s7, s11`) certification & multi-chunk continual endurance audit
