# Arm V8 Research Program Plan — Frontier Continual Tiled Intelligence

**Date:** 2026-12-30  
**Base Checkpoint:** `V7-G8` (`tiles-v7-g8-sparse128-opcopy-s7`, `33.62M` params inside `11.0 MiB` L1 RAM / `6.25%` residency, `3.125%` active sparsity, `HOP2-FWD 91.7%`, `ARITH-TOOL 33.3%` with 5/6 components at `100.0%`, `gi-circuits-v1 dev_bpb = 1.1239`, best `V7-G7 = 1.0904`)  
**Active Predecessor:** `V7-G8b` (`tiles-v7-g8b-sparse128-op1-s7`, running in background to finish `Op1 (A)` operand-copy polish)

---

## Invariant Architectural Contract (Non-Negotiable Across Every V8 Arm)

Every V8 arm preserves `honey-world`'s core `TiledModel` identity:
1. **Bounded Training & Bounded Inference:** Heavy runs execute strictly under `honey_world.bounded` (`--max-memory-mib` / `--wall-seconds` / `--min-available-gb`), with constant L1 tile residency (`resident` fixed while total `n_tiles` scales) and disk-backed `PackedSlabStore`.
2. **Trained Routing & Load Balancing:** `diff_route=True` + DeepSeek-V3 `aux_free_balance=True` (scaling to `ProductKeyTileRouter` at `K >= 1,024`).
3. **Native Tile Primitives & Activation Functions:** SwiGLU FFN, cross-head `self.o`, QK-RMSNorm, ALiBi / hybrid attention, wave-local residual boosting, and clean FP32-scale INT8 optimizer moments (`pager.py`).
4. **Tiled Paging Architecture & Exact Resumeability:** Step-exact atomic `core.pt` + `train_state.pt` + `tiles.slab` checkpoints (`SIGTERM`-safe) with progressive dense-to-sparse mitosis (`grow.py`).
5. **Verbatim Paired Evaluation:** Every completed arm logs full paired **greedy (`T=0.0`)** + **nucleus (`T=0.8, p=0.9`)** verbatim outputs into `findings/INFERENCE-LOG.md` and syncs `findings/textbook.html`, pushed frequently to `origin/main`.

---

## Execution Priority & 8 Falsifiable Arms Across 4 Tracks

### Priority 1 — Track 3: Clean Post-Fix Cross-Window `DeltaPheromoneField` Memory (`V8-M1a` / `V8-M1b`)
*Motivation:* Re-evaluate `src/honey_world/tiles/delta_pheromone.py` (`delta_rank=32` Householder contractions + Titans causal surprise momentum + `DOC_END (0x03)` reset) **for the first time since fixing the `pager.py` FP16-scale underflow bug**. Facts appear strictly in Window 1 (`bytes [0..255]`) and the query `Q: a? A:` appears strictly in Window 2 (`bytes [256..511]`) with **zero facts inside Window 2's attention window**.
- **Arm `V8-M1a` (Dense-4 Isolation):** `dense-4` (`chunk_size=0`), `--sequential`, `--delta-rank 32 --delta-householder --surprise-momentum 0.7 --reset-on-doc-end --delta-contrastive 0.1` on `work/corpora/gi-xwin-hop2-v1/train.txt` (`6,000` aligned `512`-byte episodes, `64`-symbol vocabulary -> `249,984` possible 2-hop chains, `0` `(a, b, c)` triple overlap with `xwin_probes.json`).
- **Arm `V8-M1b` (`4 -> 16` Sparse Tiled Mitosis):** Grow `V8-M1a`'s crystallized cross-window memory core to `16` sparse tiles (`chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True`) to prove trained chunk routing preserves and scales cross-window associative recall.
- **Pass / Falsify Bar:** Evaluated with `scripts/eval_xwin_memory.py` across 3 conditions (`WARM` vs `ZERO` vs `SHUFFLED` Window-1 fast state):
  - **Pass:** `WARM` answer-span `bpb` beats BOTH `ZERO` and `SHUFFLED` by **`>= 0.30 bpb`** AND achieves **`>= 40%` cross-window unseen `XWIN-FWD/REV` exact match** while `ZERO` stays near `0%`.

### Priority 2 — Track 1: 8-Bit Paged Per-Tile Muon Optimizer (`V8-O1`)
*Motivation:* Moonshot AI's *Moonlight* (2025) and *On Quantizing the State of the Muon Optimizer* (2025–2026) show 8-bit Muon delivers `~2x` MoE sample efficiency while **dropping the second-moment buffer `v` entirely** (eliminating `v`-underflow bugs by construction and cutting paged tile optimizer bytes ~50%).
- **Design:** Add hybrid `muon_step` in `pager.py` for 2D tile matrices (`q, k, v, o, w_gate, w_up, w_down`) using 1 INT8 momentum buffer `m` + 5-step Newton-Schulz orthogonalization + Moonlight RMS scaling; retain FP32-scale INT8 AdamW for `Core` (`emb`, `router`, norms).
- **Pass / Falsify Bar:** Head-to-head vs `V7-G3` (`dense-4` open-vocab `1,500` steps) and `V7-G5` (`k32`). **Pass:** `>= 1.4x` faster convergence to `< 1.50 bpb` / unseen hop-2 elbow, `~45%` smaller disk optimizer state per tile, `< 15%` wall-clock overhead.

### Priority 3 — Track 2: Ouro Looped Latent Waves (`V8-D1`)
*Motivation:* *Ouro* (ByteDance Seed, Nov 2025) treats recurrent latent depth `T in {1..4}` as a third scaling axis, matching `3-4x` larger dense models specifically on multi-hop knowledge manipulation. Directly breaks our 4-wave serial depth ceiling (`HOP3-ZEROSHOT = 8.3%`).
- **Design:** Upgrade `src/honey_world/tiles/deliberate.py` with Ouro's entropy-regularized depth allocation objective (preventing early-exit collapse) reusing waves `W1..W2` with input anchoring.
- **Pass / Falsify Bar:** Mixed 2-hop + 3-hop open-vocab training evaluated on `HOP3` + strictly unseen `HOP4-ZEROSHOT`. **Pass:** `HOP3 >= 70%` and unseen `HOP4-ZEROSHOT >= 25%` using `T=3..4` loops while easy tokens halt at `T=1..2`.

### Priority 4 — Track 2: H-Net Differentiable Cosine-Similarity Dynamic Chunking (`V8-C1`)
*Motivation:* *H-Net* (Hwang, Wang & Gu, Jul 2025) replaces heuristic entropy thresholds with an end-to-end differentiable boundary router $p_t = \frac{1}{2}(1 - \cos(q_t, k_{t-1}))$ trained with a target `4:1` compression-ratio loss, giving up to `4x` data efficiency and `4x` effective context window (`256 -> 1,024` bytes) while staying 100% tokenizer-free.
- **Design:** Upgrade `src/honey_world/tiles/patcher.py` from `ent_bits > 1.8` to differentiable cosine-similarity dynamic chunking feeding `1,024`-byte windows as `256` latent patches into `TiledModel` waves.
- **Pass / Falsify Bar:** Matched-FLOPs comparison on `gi-circuits-v1` + `1,024`-byte `HOP2-DIST` (16 distractors). **Pass:** `+30 pp` on `1,024`-byte `HOP2-DIST` at matched step time and lower Python code `dev_bpb`.

### Priority 5 — Track 1: Native INT8/INT4 Packed Tile Slabs + Product-Key Growth (`V8-O2`)
*Motivation:* Combine *Edge0* prerouting, *PagedMoE* cross-precision slabs, and *UltraMemV2/PEER* Product-Key routing in native `tiles/pager.py` + `tiles/grow.py` to scale ground-up `TiledModel` past `250M+` parameters inside `11 MiB` L1 RAM on a laptop CPU.
- **Design:** Port quantized weight slabs (`--slab-bits 8` / `4`), periodic delta folding, `dense-router -> ProductKeyTileRouter` upgrade path, and async `l2_prefetch` wave-ahead prefetching.
- **Pass / Falsify Bar:** Grow `128 -> 1,024` tiles (`~268M` params) inside fixed `resident=8` (`11 MiB` L1 RAM = `0.78%` residency) and `< 400 MiB` total RAM. **Pass:** `< 1.15x` slowdown vs `k128`, `>= 2.5x` smaller slab on disk, `HOP2-FWD >= 85%` preserved.

### Priority 6 — Track 3: 3-Clock Nested Continual Plasticity (`V8-M2`)
*Motivation:* *Nested Learning* (NeurIPS 2025/2026) splits fast test-time memory, medium-clock plastic experts, and slow-clock structural anchors to eliminate forgetting on non-IID streams.
- **Design:** Slow-clock `Core` + `Wave 0` (`core_lr_scale=0.05`), spawn a mountable 16-tile Specialist Pack (`tiles/specialist.py`) trained strictly on `honey-world`'s own Python source tree + commit diffs while base tiles stay frozen.
- **Pass / Falsify Bar:** New Python repo `dev_bpb` drops cleanly with **`< 2 pp` forgetting** on `HOP2-FWD`, `BROKEN-UNKNOWN`, `ARITH-TOOL`, and `STORY`, plus instant pack mount/unmount toggle.

### Priority 7 — Track 4: Ground-Up Code + FIM + Verifier-Grounded Tool Loop (`V8-R1`)
*Motivation:* Deliver practical daily coding utility from our bounded ground-up engine by pairing AST/syntax verification hooks (`[ast_ok]`, `[calc:...]`) with Fill-in-the-Middle spans and `(broken_code + traceback -> verified_patch)` traces.
- **Pass / Falsify Bar:** Held-out Python FIM exact-line completion % and AST-valid edit rate inside `<= 512 MiB` RAM.

### Priority 8 — Track 4: Always-On `ContinualDaemon` 5-Domain Endurance Test (`V8-R2`)
*Motivation:* Validate real sovereign always-on pretraining across 5 sequential non-IID domain shifts (Graphs -> Arithmetic -> Stories -> Python Core -> Tests) with `bpb` surprise gating, `75%/25%` tile-matched replay, and simulated `SIGTERM` restarts.
- **Pass / Falsify Bar:** Monotonic improvement on each new domain, `< 5 pp` retroactive forgetting across all 5 domains, `>= 30%` compute saved via surprise gating, and bit-exact resume across restarts.

---

## Execution Order
1. Wait for `V7-G8b` (`task-1914`) completion, log & push.
2. **`V8-M1a` -> `V8-M1b`** (clean post-fix cross-window `DeltaPheromoneField` memory — dense-4 then sparse-16 mitosis).
3. **`V8-O1`** (8-bit paged per-tile Muon optimizer).
4. **`V8-D1`** (Ouro looped latent waves for `HOP3`/`HOP4`).
5. **`V8-C1`** (H-Net cosine-similarity dynamic chunking for `4x` context).
6. **`V8-O2`** (native INT8/INT4 slabs + Product-Key `128 -> 1,024` tiles = `268M` params).
7. **`V8-M2` -> `V8-R1` -> `V8-R2`** (nested specialist packs -> real code + verifier loop -> always-on daemon endurance).
