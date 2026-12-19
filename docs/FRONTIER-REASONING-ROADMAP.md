# Roadmap to Frontier-Level Local Reasoning & Output (`Honey-World` → `Lexame`)

**Date:** 2026-12-18  
**Status:** Program Review & Stage-Gated Research Roadmap (`[implemented]` vs `[planned]` vs `[speculative]` tagged explicitly per `AGENTS.md`).  
**Core Constraint:** 100% local corpus, self-defined training philosophy (no teacher-LLM distillation, no cloud cluster, no unbounded RAM/VRAM), strict bounded residency (`<= 3.5 GiB` commit cap on commodity 8 GB GPU), and pre-registered 2-seed falsification gates.

---

## 1. Program Review: What Is Proved vs. What Still Blocks Reasoning

### What the Program Has Empirically Proved (`[implemented]`)
1. **Bounded Residency Decouples Capacity from VRAM (`TILED-CORE-SPEC.md` Steps 1, 2, 4):**
   - Exact per-tile gradients stream through `resident = 2` tiles (`tiles/step.py`), scaling to **62.98M params (`1.4767 bpb` in `2,530 MiB`)** and **1.00B params (`1,017` tiles at `1.96 s/step` in `2,941 MiB`)** via causal lookback chunk routing + Host-RAM `L2PageStore(16)` (`tiles/pager.py`).
2. **Positional Multi-Scale Attention + Multi-Wave Depth Beat Flat Associative Lookup:**
   - 4-head parameter-free ALiBi (`4B/16B/64B/256B` slopes, `tiles/model.py:67-84`) dropped `dev_bpb` by **`-1.55 bpb`** (`3.1829 → 1.6359`, beating the `2.08 bpb` dense non-paged world-model baseline) and unlocked multi-sentence English.
   - Disjoint 2-wave composition (`Arm P1`, `tiles/step.py:35-132`) beat a 100% parameter-, FLOP-, and I/O-matched flat control by **`-0.1037 bpb`** (`1.6216` vs `1.7253`) in `580 MiB` less memory.
3. **Neurogenesis Solves Cold-Tile Starvation:**
   - Cold-starting 1,018 tiles stalled at `4.408 bpb` (`~15.7` updates/tile), while progressive tile splitting (`16 → 32 → 64`, `tiles/grow.py`) drove loss monotonically `1.6216 → 1.5119 → 1.4767 bpb`.
4. **Stigmergy & Geometric Auditability (`Plato's Key`):**
   - Dual-channel signed trails (`P+ - wP-`) expanded representation `eff_rank` `+45%` (`6.5 → 9.4`) and yielded **99.6% cross-seed Orthogonal Procrustes functional transfer** (`seed 7 → seed 11`, `α = 1.012`).
   - Stream-centered contrastive Delta-Rule `32×32` matrices (`Arm P2c`, `tiles/delta_pheromone.py`) eliminated global-bias shortcuts (`S_mean = 0.0000`) and beat detached `C2` by **`-0.1328 bpb`** on `flower-cross` (`2.9862` vs `3.1190`).

### What Still Separates Today's System from Frontier Reasoning (5 Honest Gaps)
1. **`TILED-CORE-SPEC.md` Step 3 Gate Is Still Unpassed (`>2σ` Far-Gap Variable Binding on 2 Seeds):**
   - Across earlier runs (`INFERENCE-LOG.md:8-100`) and our 600-step `G1` pilot (`warm - shuf = -0.00011`), true multi-window entity/variable binding (`[hag is qom] ... 256 B ... [qom -> pun] => hag -> pun`) is not yet solved. Why? **Derived Bound B1 (`FLOWER-SPEC.md:78-82`)**: writing on every byte floods fixed-size memory in a few positions. Writes must be **sparse, event-gated, and isolated per Flower region `M_i` (`D1`)**.
2. **Raw Byte Window Horizon (`256 B ≈ 45 words`):**
   - Multi-step deduction requires holding premises, intermediate steps, and conclusions simultaneously (~300–1,000 words). Spending 1 attention slot per ASCII letter wastes 80% of sequence compute on predictable orthography.
3. **Open-Loop StepJEPA Latents (`WORLD-TEXT-SPEC.md:31-32`):**
   - Today's StepJEPA latents act only as an auxiliary regularizer; bytes are not decoded *from* multi-step latent deliberation (`z_0 → z_1 → ... → z_K`), and halting collapsed to `1.00` steps (`INFERENCE-LOG.md:43`).
4. **Passive Next-Byte Imitation (`CE`) Cannot Discover Deduction Beyond the Corpus:**
   - Frontier reasoning (cf. AlphaZero, DeepSeek-R1 pure RLVR) requires **closed-loop local verification**: generating candidate reasoning chains and reinforcing routes/tiles/pheromones that pass deterministic local verifiers, not merely imitating static text.
5. **Continual Consolidation Without Forgetting (`Retention R_i ≈ 0`, `FLOWER-SPEC.md:38`):**
   - Scaling across dozens of constitutional domains without catastrophic forgetting requires coupling neurogenesis (`split_checkpoint`) with selective tile cooling/freezing and `D5` ternary crystallization.

---

## 2. Architecture & Stage-Gated Roadmap (`Stage 1` → `Stage 6: Lexame`)

```mermaid
flowchart TD
    S1["Stage 1: Sparse Event-Gated Flower Memory (D1 + B1 Fix)\nSolve >2σ Far-Gap Binding (48–512 B) on 2 Seeds"] --> S2
    S2["Stage 2: Entropy Byte-Patching (Tokenizer-Free Concept Patches)\nExpand 256-Slot Horizon from ~45 Words to ~400+ Words"] --> S3
    S3["Stage 3: Latent-Conditioned Deliberation Waves (System-2 StepJEPA)\nAdaptive K-Wave Scratchpad Rollout Before Byte Emission"] --> S4
    S4["Stage 4: Constitutional Verifier Flowers (Self-Play & Local RLVR)\nExecutable Logic / Math / Code / Counterfactual Outcome Credit (D3)"] --> S5
    S5["Stage 5: Continual Neurogenesis + Cooling Swap (D2 Bandit + Retention)\nGrow 64M -> 250M -> 1B+ Tiles With R_i ~ 0 Forgetting"] --> S6
    S6["Stage 6: Lexame Consolidation (D5 Evidence-Stepped Ternary Tiles)\nSub-3 GiB Edge Reasoning Engine Audited by Plato's Key"]
```

---

### Stage 1: Solve the Step-3 Gate — Sparse Event-Gated Flower Regions (`D1` + `B1` Fix) `[planned]`
- **Mechanism:**
  1. Partition `DeltaPheromoneField` into **Flower-isolated regions `M_i`** (`D1`: writes from flower `i` go only to `M_i`; reads query `Σ_j β_j(x) Read(M_j, q)`).
  2. Fix **Derived Bound B1** via **Surprisal-Spike Sparse Writes**: enforce an L0/top-k write budget (at most `2–4` key-value writes per 256-byte window, triggered only when z-scored surprisal + entity distinctiveness exceeds threshold `τ`), so a rank-32 matrix retains **8–16 windows (`2,048–4,096 B`)** of salient entity bindings without overwriting!
  3. Couple with multi-wave composition (`waves = 2` or `4`, `Skate G3`).
- **Exit Gate (Mandatory before Stage 4/5 scaling):**
  - On **2 independent seeds (`s7, s11`)**, `cue_gap` (60 pairs/cell) at `48, 128, 256, 512 B` beats **both** plain and unpaired/shuffled controls by `> 2×` seed spread (`FLOWER-SPEC.md` §D4), AND `both_correct` on disjoint-vocabulary mirrored twins (`honey_world.probes`) exceeds chance by `> 3σ`.

### Stage 2: Tokenizer-Free Entropy Byte-Patching (4–8× Semantic Horizon) `[planned]`
- **Mechanism:**
  - Keep raw bytes (`0..255`) as the sole external interface (zero BPE vocabulary bias!).
  - Add a tiny always-resident **2-layer local byte encoder/decoder** (`~2M` params in `Core`) that segments byte streams dynamically at **predictive-entropy spikes** (`H(p_t) > θ`, Pagnoni et al. 2024 BLT): predictable word interiors (`"t-h-e"`, `"i-n-g"`) merge into single concept patches (`~4.5` bytes/patch), while paged tiles route and attend over **256 concept patches (`≈ 1,150 bytes / ~220 words`)** (or 512 patches ≈ 450 words) in the exact same VRAM!
- **Exit Gate:**
  - At equal wall-clock training time and `< 3.2 GiB` commit, patched tiled core beats byte-flat tiled core on held-out `bits/byte` AND extends `cue_gap` reach from `256 B` to `>= 1,024 B` on 2 seeds.

### Stage 3: Latent-Conditioned Deliberation Waves ("System-2" StepJEPA + Stigmergy) `[planned]`
- **Mechanism:**
  - Close the open loop in `WORLD-TEXT-SPEC.md:31-32`: before emitting bytes for a decision chunk `c_k`, run `K ∈ {1..6}` **silent latent waves** over the paged tile banks where Wave `w` reads and updates a working stigmergic scratchpad `z_{w} = z_{w-1} + TileWave(z_{w-1}, M)` trained jointly by:
    1. **Latent-conditioned byte decoding** (`CE` on `c_k` conditioned directly on `z_K`), and
    2. **Contrastive EMA StepJEPA prediction** (predicting future patch latents `y_k` against hard twin negatives so `z_w` plans macro-structure rather than surface punctuation).
  - Prevent halting collapse (`INFERENCE-LOG.md:43`) via an explicit **ponder-gain gate**: wave `w+1` executes during inference/training whenever predictive entropy `H(logits(z_w))` exceeds confidence threshold `η_halt`.
- **Exit Gate:**
  - 2-hop and 3-hop transitive variable binding (`A -> B, B -> C, C -> D => A -> D` on **disjoint OOD symbols**) reaches `>= 80%` `both_correct` on 2 seeds where `K=1` scores `< 55%`, with `mean_halt_steps` scaling monotonically with hop count (`h=1 < h=2 < h=3`).

### Stage 4: Self-Defined Local Corpus & Constitutional "Verifier Flowers" (Local RLVR) `[planned / speculative]`
To reach **frontier-level reasoning from a fully local corpus without external LLM teachers**, replace passive web-scraping with a **5-Tier Self-Defined Constitutional Flower Suite**, governed by **Gain-Driven Bandit Interleaving (`D2`: `π_i ∝ max(ε, ΔG_i)`)**:

| Flower Tier | Local Source / Generator (`100% Local`) | Paired Deterministic Verifier (Zero Teacher LLM) | Capability Forged |
|---|---|---|---|
| **F1: Linguistic & Narrative Primitives** | Curated public-domain stories, essays, grammars (`TinyStories`, clean `WikiText`, Project Gutenberg) | Entity-coreference & twin-swap consistency probes | Fluent syntax, narrative coherence, coreference |
| **F2: Formal Logic & Deduction** | Procedural natural-language deduction generator (syllogisms, graph reachability, constraint satisfaction, set algebra rendered in varied prose) | Exact symbolic solver (`0/1` proof-step & conclusion check) | Multi-hop variable binding, Modus Ponens, contrapositives, search |
| **F3: Executable Math & Algorithmic Code** | Local math derivations + self-contained Python/Rust micro-programs & algorithmic traces | Sandboxed local interpreter / unit-test / equation evaluator | Exact symbolic manipulation, state tracking, self-debugging |
| **F4: Counterfactual & Causal World Twins** | Paired physical/causal scenarios where *one* premise flips (`if X had not happened...`) | Mirrored-twin outcome inversion check (`both_correct = 1` iff both twins flip cleanly!) | Shortcut immunity, causal world modeling over surface correlation |
| **F5: Epistemic Calibration & Abstention** | Unanswerable / under-determined premise sets paired with answerable twins | Rewards explicit `"insufficient evidence"` when premises under-determine `y`, penalizes hallucination | Zero-hallucination discipline, knowing what is unknown |

- **Self-Play Local Outcome Credit (`D3` Anchor-Time Policy Update):**
  - On Verifier Flowers (`F2–F5`), sample `G = 4..8` candidate reasoning-trace + answer rollouts per prompt from the current bounded model.
  - Score each candidate with the flower's deterministic local verifier `r_g ∈ {0, 1}` (plus intermediate trace consistency).
  - Compute group-normalized local advantage `A_g = (r_g - mean(r)) / (std(r) + ε)` (GRPO-style, zero critic network memory!) and apply `D3` anchor-time updates weighted by `A_g` to the visited tiles, router, and pheromone write gates!
  - **Self-Curriculum Growth:** As accuracy on `h`-hop problems in `F2/F3` passes `85%`, `D2`'s gain bandit `ΔG_i` naturally drops on easy hops and shifts sampling probability `π_i` to `h+1` complexity—an endogenous open-ended reasoning curriculum!
- **Exit Gate:**
  - Verified local RLVR arm beats supervised-only (`CE`) control trained on the exact same corpus/compute by `>= +20%` absolute accuracy on held-out OOD multi-hop logic (`F2`), arithmetic/code traces (`F3`), and unanswerable abstention (`F5`) across 2 seeds.

### Stage 5: Continual Neurogenesis + Cooling Swap (`64M → 250M → 1B+`) `[planned]`
- **Mechanism:**
  - Combine `split_checkpoint` (`tiles/grow.py`) with **Tile Load/Conflict Splitting** and **Cooling Swap (`textbook.html:387`)**:
    - Split only tiles whose gradient conflict or routing load saturates (`top-25%` overburdened tiles), leaving settled foundational tiles frozen (`0` disk writes, `0` forgetting!).
    - Couple with `Arm P4` (`L2PageStore` + causal lookback chunk routing) so per-step compute and `< 3.2 GiB` memory stay **completely flat** even as total colony capacity crosses `250M → 1B → 4B` parameters on NVMe SSD.
- **Exit Gate:**
  - Across sequential Flower phases `F1 → F2 → F3 → F4`, **Retention `R_i` (`FLOWER-SPEC.md` §D4)** loses `< 5%` of prior-flower probe accuracy while total capacity grows `4×` inside `<= 3.5 GiB`.

### Stage 6: `Lexame` Consolidation — `D5` Evidence-Stepped Ternary Crystallization & Plato's Key Audit `[speculative]`
- **Mechanism:**
  - Once Stage 1–5 pass in FP32/BF16, engage **`D5` Evidence-Stepped Ternary Crystallization (`FLOWER-SPEC.md` §D5)** on settled tiles and flower memory banks (`2 bits/trit` → **16× smaller page files**, so an entire **1B-parameter colony fits in ~250 MB of RAM with zero SSD paging during inference!**).
  - Use **Plato's Key Orthogonal Procrustes (`R = UV^T, α`)** + `eff_rank` at every growth & quantization boundary to verify that ternary crystallization preserves the learned reasoning manifold (`Procrustes recovery >= 98%`, `Δ accuracy <= 2%`).

---

## 3. Immediate Next Concrete Milestones (Connecting Live `/skate` Waves to Stage 1)

1. **Finish `Skate G3` (`tiles-p1-4wave-k16v2-s7`, running now):** Settle whether `4` disjoint waves beat `2` disjoint waves (`1.6216 bpb`) at `15.80M` params & `8` tile evals/token.
2. **Finish `Skate G2` (`64 → 128` Neurogenesis Rung 3, `125.9M` params):** Confirm monotonic scaling below `1.4767 bpb` on mixed curriculum with `L2PageStore(16)`.
3. **Build Stage-1 `B1` Fix (`--sparse-write-topk 4` + per-flower `DeltaPheromoneField` regions `M_i`):** Run the 2-seed 60-pair `cue_gap` (`48–512 B`) & `honey_world.probes` mirrored-twin gate to officially pass `TILED-CORE-SPEC.md` Step 3.

---

## Rev 3 Dual Adversarial/Advocate Review Fixes (2026-12-19)

Synthesized from independent Adversarial + Advocate reviews after `G2` (`125.93M`, `2,661 MiB`, `2.8275 → 2.4527 bpb`) and `G5` (`step 750: 1.6291` vs `C2 1.8981 bpb`):

1. **Stage 1 (`G5`) Wiring Fix (`step.py:216-218`, `delta_pheromone.py:98-115`):**
   - **Bug caught:** `step.py:216-218` called `delta_pheromone.update_out_of_place(...)` without `flower_ids` or `salience_list`, routing all streams to `region 0`, diluting `S` by `1/flower_regions` via `regions.mean(dim=1)`, falling back to `w_beta` instead of surprisal, and omitting `regions` from `core.pt` save/load (`step.py:265-269, 307-311`).
   - **Fix:** Pass per-stream `flower_ids` and `salience_list` into `update_out_of_place()`, normalize readout over active regions (or flower-conditioned weights), and serialize `regions` in `core.pt`. Re-verify `G5` on 2 seeds (`s7, s11`) after this fix before claiming `D1 + B1` closure.
2. **G2 Chunk-32 Router Mismatch & Differentiable Router Credit (`step.py:89, 335`):**
   - **Bug caught:** `sum_tiles()` (`step.py:335`) uses unweighted hard `topk` (zero CE gradient into `core.router.weight`), and `balance_loss` (`step.py:89`) computes `probs_w` on un-chunked logits even when `chunk_size=32`.
   - **Fix:** Weight visited tile outputs by differentiable `visits * softmax(r_topk)` in `sum_tiles()` and Phase-B backward; compute `balance_loss` on chunk-pooled logits when `chunk_size > 0`; train the new `G5` parent with `chunk_size=32` from step 0 so `16 → 32 → 64 → 128` neurogenesis has zero router distribution shift.
3. **Stage 2 (`EntropyBytePatcher`) & Stage 3 (`DeliberationController`) Integration Fixes:**
   - **Stage 2:** Use fixed-budget top-`P` entropy-boundary selection per sequence so `[B, P, D]` stays rectangular for `batch_grid` / ALiBi, and backprop `emb_grad` through the local byte encoder VJP.
   - **Stage 3:** Accumulate per-tile gradients across all waves before a single post-loop `adam_step` per tile (safe variable-`K` tile reuse without in-place corruption), and decouple training (`K ~ Uniform(1..K_max)`) from inference-time halting (`KL(p_w || p_{w-1}) < ε`).

---

## Process Audit & External Bio/ML Synthesis (2026-12-19)

### 1. Five Process & Code-Seam Findings (`[implemented]` audit)
1. **Worktree-Scaffold vs. Loop-Seam Gap:** Pre-staging `s1..s4` tested isolated module shapes rather than `TiledModel.step()` / `predict()` invariants:
   - `step.py:293` `_extract_flower_ids` collides on `sum(b"F2_D") % 6 == sum(b"F5_A") % 6 == 1`, 80% of `gi-flowers-v1` lacks `[FLOWER:]` headers, and `DOC_END (0x03)` does not reset `delta_pheromone`.
   - `patcher.py:58-62` pools `h[bi, s:e].mean(0)` without a causal local byte decoder (`Z_{p-1} -> bytes[s:e)`) or `entropy_head` loss.
   - `deliberate.py:53` halts on batch-mean byte entropy (`< 1.2` bits), which collapses to `1` step on predictable word-interior English bytes.
2. **Test-Time Memory Frozen at Inference (`step.py:333, 365-382`):** `load()` restores training `S[32, K, 32, 32]` (reading stale `S[0]` at `B=1`) and `greedy()`/`predict()` crop `seq[-256:]` without writing evicted prefix bytes into `DeltaPheromoneField`.
3. **60-Second Micro-Diagnostic Gate Required:** Check gradient flow (`core.router`, new heads), fast-weight spectral norm `||S_t||_2`, and strict causality (`grad(logits_t, x_{>t}) == 0`) in 60s before launching 1h bounded runs.
4. **Corpus Document-Count Skew & Missing Traces (`curate_gi_flowers.py:44-88`, `verifiers.py:20-48`):** Short ~70 B procedural items represent >74% of `0x03` transitions (causing `[FLOWER:F2_DEDUCTION]` bleed) and omit intermediate arithmetic steps (risking GRPO `std(r) = 0`).
5. **Eval Paging Bottleneck (`step.py:352-381`):** Re-evaluating 256 prefix bytes through `capacity=2` causes ~5,120 tile page-ins per 320-token completion (~5–7 tok/s); needs per-wave prefix KV caching before Stage-4 RLVR.

### 2. Seven External Biological & 2025–2026 ML Upgrades (`[planned]` / `[speculative]`)
- **Titans Surprise Momentum & Nested Continuum Memory (Behrouz et al., 2025; NeurIPS 2025):** Replace single-byte `topk(4)` with causal surprise momentum `U_t = eta * U_{t-1} + surprisal_t` so multi-byte entity spans are written intact; run nested decay rates across regions.
- **Gated DeltaNet / DeltaProduct Householder Contractions (Yang et al., ICLR 2025; Siems et al., 2025):** Explains `tiles-stage1v2-c0-s7` (`alpha=0.50` -> `1.7276` vs `alpha_eff=0.083` -> `1.5310`); apply `topk` sparse rank-1 Householder contractions sequentially with `||k||=1, beta in (0, 1)`.
- **Recurrent-Depth Latent Reasoning — Huginn (Geiping et al., NeurIPS 2025):** Train Stage 3 with `r ~ LogNormal`, continuous input `ctx` re-injection, and post-wave accumulated tile `adam_step`; halt per-token at inference via `KL(p_r || p_{r-1}) < eps`.
- **H-Net Dynamic Chunking & BLT Causal Local Decoder (Hwang, Wang & Gu, 2025; Pagnoni et al., 2024/2025):** Pair `EntropyBytePatcher` with a 1-layer causal local byte decoder (`h_t + Proj(Z_{p(t)-1}) -> logits_t`) and compression-ratio loss.
- **DeepSeek-V3 Auxiliary-Loss-Free Routing (2025):** Select tiles via `s_i + b_i` (out-of-autograd traffic bias `b_i`) and weight visited tile outputs by unbiased differentiable affinities (`0` gradient conflict, fixing `chunk_size=32` `+0.31 bpb` tax).
- **Insect Mushroom Body (KC-MBON-DAN + APL) & Synaptic Tagging/Capture (Frey & Morris):** Learned compartment read gates `sum_m w_m(x) S_m q` + periodic "sleep distillation" from persistent fast `S` bindings into paged slow tiles.
- **Ant Quorum Sensing & ACh/NE Uncertainty Gating (Pratt et al.; Yu & Dayan, 2005):** Smooth contractive updates (`beta <= 0.15`) within documents; reset `S[b]` on `DOC_END = 0x03` / regime shifts.
