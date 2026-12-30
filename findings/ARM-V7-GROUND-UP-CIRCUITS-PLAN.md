# Research Arm Plan: V7 Ground-Up Training Recipes & Algorithmic Circuit Formation (2026-12-29)

**Mandate:** Build and master **ground-up training recipes** on our native memory-paged `TiledModel` (`src/honey_world/tiles/{model,step,train,pager,grow,continual,hierarchy}.py`) — **without** relying on prebaked external foundation weights (`Qwen`, etc.). Every run must be **deterministically resumeable** at step granularity, bounded in memory (`<= 1.0 GiB` CPU laptop rung; `<= 3.4 GiB` GPU scale rung), and pushed continuously so training and recipe discovery survive restarts or machine handoffs.

---

## 1. Root-Cause Diagnosis: Why Ground-Up `TiledModel` Stalled at Hop-1 (`s1 -> s2 -> s2`)

Auditing `src/honey_world/tiles/model.py`, `step.py`, `train.py`, and our empirical falsifiers (`c0f88f3` Phase 4 at `1.3291 bpb`, plus the `H1–H3b` shortcut/collapse diagnostics) isolates **seven orthogonal mechanistic bottlenecks** preventing ground-up multi-hop composition (`A -> B -> C` + calibrated `UNKNOWN`):

| Axis | Current `TiledModel` State (`model.py` / `step.py` / `train.py`) | Mechanistic Failure Mode | V7 Ground-Up Lever |
| :--- | :--- | :--- | :--- |
| **0. Step-Exact Resumeability** | `--resume` reloads `core.pt` + `tiles.slab`, **but** resets loop `index=1`, `rng=default_rng(seed)`, `offsets`, and `MicroReplayBuffer`, and only saves `if improved` (`train.py:114-195`). | Killed/restarted runs replay batch 1, reset WSD LR phase, and lose intermediate progress on plateaus. | **Arm V7-R0:** Atomic `train_state.pt` (`global_step`, `np_rng_state`, `torch_rng_state`, `offsets`, `replay`, `best_bpb`, `lr_damp`, `curve`) + periodic `--save-every` checkpointing. |
| **1. Attention Output Mixing (`w_o`) & Residual Path** | `Tile` (`model.py:58,129,144`) has `q, k, v` with **no cross-head `w_o` projection** (`out = attended + w_down(...)`). Head `h` can only write into fixed slice `[h*dh:(h+1)*dh]`. | Induction head in slice `0` cannot project a retrieved value directly into the query subspace read by slice `2` in the next wave without burning FFN capacity. | **Arm V7-A:** Add `self.o = nn.Linear(d, d, bias=False)` + QK `RMSNorm` + clean pre-norm residual `x -> x + o(attn(norm(x))) -> + ffn(norm(.))`. |
| **2. Positional Geometry (ALiBi Recency Bias vs Content Lookup)** | `4H-ALiBi` (`model.py:82,114`) applies monotone distance penalty `-slope * (pos_q - pos_k)` on **all** heads. | When predicting after `s1 -> s2 ->`, token `s2` (2 bytes back) suffers `0` penalty while earlier edge `s2 -> s3` (60+ bytes back) is heavily penalized $\implies$ **recency self-copy (`s1 -> s2 -> s2`)**. | **Arm V7-B:** **Hybrid RoPE / NoPE-ALiBi Heads** — rotary relative phase on half the heads (for local byte/induction shifts) + `0`-slope (`NoPE`) content-only heads for distance-invariant key lookup. |
| **3. Serial Algorithmic Depth (Bytes $\to$ Symbols $\to$ Hop-1 $\to$ Hop-2)** | `waves = 2` (`c0f88f3` / V4 ladder) gives only **2 serial attention passes** per byte. | Wave 1 groups raw bytes (`'s','1','2'`) into symbol representations; Wave 2 forms 1-hop previous-token/induction (`s1 -> s2`). **Zero serial depth remains** for hop-2 (`s2 -> s3`). | **Arm V7-C:** **`waves = 4` vs `waves = 6` Disjoint Wave Banks** + optional Stage-3 `DeliberationController` recurrent latent passes (`deliberate.py`) at matched active FLOPs. |
| **4. Target & Loss Geometry (Copy Shortcuts & Prior Collapse)** | Uniform next-byte CE (`1×` across prompt + narrative + answer) and single-example / unbalanced batches (`H1–H3b`). | Model games `forward` via verbatim fact copying (`H1/H2`), collapses to highest-prior `UNKNOWN` (`H3a`), or memorizes shared symbol prefixes (`t*` in `H3b`). | **Arm V7-D:** **Span-Weighted / Prompt-Masked Contrastive Batches** — prefix-diverse symbol pools, **matched 4-tuple micro-batches** (`{forward, reversed, distractor, broken}` on the *same* symbol graph per step), and target-span loss weighting (`--target-loss-weight`) mixed with `50%` prose/code corpus. |
| **5. Autoregressive Hop Reset vs Latent Multi-Hop** | Direct jump (`Q: A? ANS: C`) vs structured scratchpad (`A -> B -> C. A: C`). | Direct jump demands full 2-hop circuit inside one forward pass; scratchpad turns 2-hop into two sequential 1-hop induction steps *if* recency copy (`B -> B`) is suppressed. | **Arm V7-E:** Compare latent direct-answer vs explicit lookup-trace (`[A]=B; [B]=C => C` / `[A]=B; [B]=? => UNKNOWN`) + unlikelihood penalty on self-loop `X -> X`. |
| **6. Cross-Chunk Episodic Fast Weights (`DeltaPheromoneField`)** | `DeltaPheromoneField` (`delta_pheromone.py`) proved `-0.1328 bpb` on `flower-cross` (`G1`), but uses rank-1 chunk writes without token-level key-value symbol binding. | Facts evicted outside `WINDOW = 256` bytes cannot be chased unless `(source -> target)` bindings write cleanly into per-tile $32 \times 32$ `S`. | **Arm V7-F:** Port V6-B's contractive **gated token-level batched delta-rule writes** into native `DeltaPheromoneField` (`step.py`) for `>256`-byte multi-chunk pointer chasing. |

---

## 2. Foundation First: Resumeability & Reproducibility Contract (Arm V7-R0)

Before running long ground-up curricula on CPU or GPU, `honey_world.tiles.train` and `checkpoint.py` will enforce **zero-loss step-exact resumeability**:

1. **Unified `train_state.pt` (saved atomically alongside `core.pt` + `tiles.slab`):**
   - Stores `global_step`, `target_steps`, `best_bpb`, `lr_damp`, `skipped_steps`, `rollbacks`, `curve`, `offsets` (for `--sequential`), `np_rng_state` (`rng.bit_generator.state`), `torch_rng_state`, and `replay_buffer` tensor slice (`MicroReplayBuffer`).
2. **Two-Tier Atomic Checkpointing (`last` vs `best`):**
   - Write via `.tmp` + `os.replace()` every `--save-every N` steps (default `50` on CPU, `200` on GPU) AND on `SIGINT`/`SIGTERM` graceful trap so `honey_world.bounded --wall-seconds` timeouts exit `0` after flushing a clean resume point!
   - Preserve `best_core.pt` separately when `dev_bpb` improves so `[spike-guard]` can still roll back to `best` while `--resume` continues seamlessly from `global_step`.
3. **Git-Pushable Run Manifests (`work/runs/<run>/report.json` + `findings/RUN-LEDGER.json`):**
   - Lightweight JSON heartbeat committed & pushed on monitor ticks (weights stay in gitignored `work/runs/`, while lightweight configs, `report.json` curves, and verbatim probe tables push to `origin/main`).
4. **Falsifiable Gate (V7-R0):**
   - **Bit-Exact Resume Invariant Test (`tests/test_resume_exact.py`):** A 20-step ground-up run executed straight through (`1..20`) must produce **bit-identical** `dev_bpb`, `core.pt` weights, `tiles.slab` pages, and `curve` to a run killed at step `10` and resumed (`1..10` then `--resume` `11..20`).

---

## 3. Ground-Up Benchmark Suite: `gi-circuits-v1` (Byte-Level Multi-Skill Curriculum)

To ensure we learn **generalizable ground-up recipes** (not brittle single-task overfits), every V7 arm trains from **random initialization (`seed=7`)** on a unified byte corpus (`work/corpora/gi-circuits-v1/{train,dev,probes}.json`, `~8–16 MiB`) mixing four balanced pillars:

1. **50% Narrative & Code Fluency Anchor (`gi-flowers-v2` + clean Python functions):** Preserves syntax, byte-to-word morphology, and general `dev_bpb` tracking.
2. **25% Prefix-Free Multi-Hop Graph Deduction (`1-hop` + `2-hop`, 4 topological variants):**
   - **Disjoint train vs held-out eval identifier pools** (`200` train identifiers like `oak`, `zinc`, `k7m`, `p3q` vs `100` unseen eval identifiers like `jade`, `flint`, `r9v`, `w4x` — **zero shared prefix**).
   - Every training graph emits **all 4 contrastive views** (`forward`, `reversed`, `distractor-padded`, and `broken-link -> UNKNOWN`) so marginal token priors cancel.
   - **Zero-shot generalization split:** `3-hop` chains (`A -> B -> C -> D`) appear **only in `probes.json`**, never in `train.txt`.
3. **15% Scratchpad Register & Carry Arithmetic / Tool-Emit Traces:**
   - Explicit digit-aligned or tool-call scratchpad (`14 + 23 = [calc:14+23=>37]; 37 - 5 = [calc:37-5=>32]. A: 32` alongside direct small-integer carry steps) to test algorithmic state carry vs tool offloading.
4. **10% Epistemic Abstention (`UNKNOWN`) Contrastive Pairs:**
   - Underspecified / missing-variable / missing-edge prompts paired 1:1 with minimally sufficient prompts so `UNKNOWN` requires true **absence detection** rather than prompt-template matching.

**Standardized 6-Probe Evaluation Harness (`scripts/eval_ground_up_probes.py`):**
Every checkpoint logs both `dev_bpb` and exact-match accuracy (`N=32` held-out prompts per category, greedy + nucleus `T=0.8, p=0.9`) across:
`[1] FLUENCY (bpb)` | `[2] HOP2-FWD` | `[3] HOP2-REV` | `[4] HOP2-DIST` | `[5] BROKEN-UNKNOWN` | `[6] HOP3-ZEROSHOT`.

---

## 4. Planned V7 Experimental Arms (Controlled One-Lever Ladder on CPU & GPU)

All arms use a **fast CPU-native scale rung** first (`d_model=192`, `n_heads=6`, `n_tiles=24`, `resident=6`, `l2_tiles=12`, `packed_slab=True`, `quantized_adam=True`, `~11.5M` params, `< 600 MiB` RSS, `~0.18 s/step` on this 2-core i7-6600U $\implies$ `2,000` steps in `~6 minutes`!), so we can falsify recipes rapidly on CPU before scaling the winning recipe up the neurogenesis ladder (`24 -> 48 -> 96 -> 256` tiles).

| Arm | Single Causal Lever Tested | Config vs Previous Rung | Falsifiable Pass Gate (Held-Out Unseen Symbols) |
| :--- | :--- | :--- | :--- |
| **V7-R0 (Baseline + Exact Resume)** | Step-exact resumeability + current `TiledModel` baseline (`waves=2`, `4H/6H-ALiBi`, no `w_o`, uniform `1×` byte CE) on `gi-circuits-v1` | `2,000` steps from scratch (`1,000 + --resume 1,000`), `batch=16` | Bit-exact resume test passes (`max_diff == 0.0`); reproduces the historical baseline signature (`FLUENCY < 1.65 bpb`, `BROKEN-UNKNOWN >= 70%`, `HOP2-REV/DIST < 15%`). |
| **V7-A (Cross-Head `w_o` + Pre-Norm QK-RMSNorm)** | Axis 1: Cross-head attention output projection `self.o` + QK `RMSNorm` + clean 2-sublayer residual (`x + o(attn)` then `+ ffn`) | V7-R0 + `attn_out_proj=True`, `qk_norm=True`, `pre_norm=True` (param-matched via `ffn_mult` adjustment) | `dev_bpb` improves by **`<= -0.04 bpb`** over V7-R0 at step 2,000 and hop-1 intermediate binding accuracy reaches **`>= 90%`** across `reversed` and `distractor` prompts. |
| **V7-B (Hybrid RoPE + NoPE Content Heads)** | Axis 2: Replace pure monotone `ALiBi` on all heads with **50% RoPE heads** (relative syntax/shift) + **50% NoPE (`slope=0`) content-matching heads** | V7-A + `pos_mode="hybrid_rope_nope"` | Breaks the `s1 -> s2 -> s2` recency self-copy trap: self-loop error rate (`pred == hop1`) drops by **`>= 50%`** and `HOP2-REV` / `HOP2-DIST` gain **`>= +20 pp`** over pure ALiBi. |
| **V7-C (Serial Wave Depth: `2` vs `4` vs `6` Waves)** | Axis 3: Algorithmic serial depth at **strictly matched active FLOPs & parameter count** (`24` tiles: `2×4` vs `4×2` vs `6×1` `waves × visits`, plus optional `stage3_delib=2`) | V7-B across `waves ∈ {2, 4, 6}` (`waves * visits = 8` or `6` constant tile evals/byte) | Monotonic multi-hop depth law: `4`- or `6`-wave model beats `2`-wave by **`>= +25 pp`** on `HOP2-REV` & `HOP2-DIST` and unlocks **`>= 30%` zero-shot `HOP3-ZEROSHOT`**. |
| **V7-D (Contrastive Graph Batching + Target-Span Weighting)** | Axis 4 & 5: Grouped 4-view contrastive micro-batches (`fwd + rev + dist + broken` per step) + `3×` answer-span CE weight + self-loop unlikelihood margin | Best wave config from V7-C + contrastive batch sampler + `target_loss_weight=3.0` | **`HOP2-FWD`, `HOP2-REV`, `HOP2-DIST` all `>= 75%`** simultaneously **AND `BROKEN-UNKNOWN >= 90%`** with `< 0.03 bpb` fluency cost on `gi-flowers-v2` dev. |
| **V7-E (Neurogenesis Scale-Up + Cross-Chunk `DeltaPheromoneField`)** | Axis 6 & Scaling: Split winning `24`-tile V7-D checkpoint (`24 -> 48 -> 96` tiles via `grow.split_checkpoint`) + token-level delta-rule `DeltaPheromoneField` across `>256`-byte multi-window gaps | `24 -> 48 -> 96` tiles (`resident=6` flat RAM) + sequential 2-window `flower-circuits` episodes | Monotonic `dev_bpb` drop across both splits (`< 1.30 bpb`), `>= 80%` in-window hop-2 deduction, and **`warm - shuf <= -0.10 bpb`** on cross-window (`>256` byte gap) hop-2 lookup inside `< 850 MiB` CPU RSS! |

---

## 5. Operational Cadence & 30-Minute Helium Monitor Protocol

1. **30-Minute Recurring Monitor (`Helium` subagent check every `30m`):**
   - Inspects active background training tasks and `work/runs/*/report.json` / `train_state.pt`.
   - Verifies finite losses, zero OOM/rollback loops, expected `s/step` throughput, and clean atomic checkpoint timestamps.
   - Whenever an arm finishes (or hits a milestone rung), runs `scripts/eval_ground_up_probes.py`, logs verbatim prompts + greedy/nucleus outputs to `findings/INFERENCE-LOG.md` and `findings/textbook.html` (per `AGENTS.md` Rules 7 & 8), commits + pushes to `origin/main` (retrying if DNS hiccups), and launches the next queued arm under `honey_world.bounded --device cpu`.
2. **Immediate Execution Order (Once Approved to Start):**
   - **Step 1:** Implement **V7-R0** (`train_state.pt` step-exact resume + graceful `SIGTERM` save + `tests/test_resume_exact.py`) and `gi-circuits-v1` generator + 6-probe harness (`scripts/build_gi_circuits.py`, `scripts/eval_ground_up_probes.py`), commit & push.
   - **Step 2:** Run the `V7-R0 -> V7-A -> V7-B -> V7-C -> V7-D -> V7-E` ground-up ladder sequentially under `honey_world.bounded`, pushing checkpoints/logs after every arm.
