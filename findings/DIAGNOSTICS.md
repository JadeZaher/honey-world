---
type: design
date: 2026-12-13
status: approved-by-owner (arms 1-4, 2026-12-13); arm 1 built and run, arm 2 corpus built, Rust work specified only
---
# Diagnostics: four arms that test the plan's load-bearing beliefs

Notation follows FLOWER-SPEC.md (D1-D5, B1-B4) and LINEAGE.md §5-6. Evidence bar
(RESEARCH-PROGRAM-2026-12.md): 2 seeds + matched control, effect > 2x seed spread. Paths below are
relative to `hexweave-gpu/` unless they start with `findings/`. Tags: **[implemented]**, **[planned]**,
**[speculative]**.

## 0. Code facts this design rests on (read from code, 2026-12-13)

**F1. The tile path is fixed in every current flower run.** `honey-flower-cross-k1-98k-20261213.json`
sets `route_training: "sweep"`, `wave_order: "tile"`, `slice_mode: "full"`. Sweep sends every anchor
through all 19 tiles along one pinned Hamiltonian path (`src/causal/CONNECTED.md:819-828`), route
gradients are off (`:833`), and `slice_mode: full` evaluates all 384 FFN channels (`:515`). So the set and
order of tiles visited and updated is independent of context: for sweep runs, I(context; tiles) = 0
exactly. Context-dependence sits only inside a visit: attention weights, FFN activations, curve knots
and memory-read weights (`connected_retrieval.rs:103-114`). Learned walks (`route_training: walk`,
`walk_visits`, `CONNECTED.md:1037-1062`) are context-dependent only per block of `anchor_batch`
positions (one route per wave, decided from the previous block's means), and only the 2026-11-29
`walk7` runs and `honey-st-wk19-s6-20261203` used them.

**F2. `anchor_exact` is the exact backprop gradient of the wave loss with respect to the wave-start
tile weights, with three truncations.** In pass 4 (`connected_tile_wave_backward.rs:42-121`) the
readout adjoint `task.input_correction` (`:46`) is handed down the reversed path; each tile's
`frame_backward` returns the adjoint for the previous tile (`:104-111`) and its parameter gradient
(`:117`), computed from that tile's pre-step forward cache (version check `:86-89`), and window-row
adjoints accumulate into `adjoint.prefix` for E. The trainer chain is pinned bit for bit to the
probe-attention walk (`CONNECTED.md:1458-1465`). Truncations:
1. **Memory read is a constant input.** `Memory::read` returns a weighted sum of stored corrections
   (`connected_retrieval.rs:103-114`) with no backward: no adjoint reaches the query (the tile input)
   through the similarity `exp(3(0.75 cos(q,in)+0.25 cos(q,out)))`, nor the records. The
   `history_adjoint` that `frame_backward` returns is used only for trace-memory gates (`:112-115`),
   which records-kind memory does not have. Records hold unit-clipped adjoints (`CONNECTED.md:123`),
   i.e. past gradients, not past values.
2. **Section read detached** when `shared` sections exist (`CONNECTED.md:1754-1762`,
   `connected_sections_read.rs:71`); not configured in the flower run.
3. **STE through trits** when the forward reads trits; `precision: fp32` in the flower run, so none.
So with `connected.history: false` (`CONNECTED.md:576-583`) and no sections, anchor_exact under sweep is
the full exact gradient of the mean per-position loss. **Lanes / `anchor_predicted` (the decentralised,
synthetic-gradient credit) are refused under sweep** (`CONNECTED.md:835`); they exist only on learned
position-order routes.

**F3. The applied update is not the gradient.** Each tile takes one Adam step on the wave-mean gradient
(`connected_tile_wave_backward.rs:272-294`, `apply(.., rate, 1.0, .., Mode::Local)`), then
`max_update_norm` clip, weight decay, `master_rms_cap` projection and the restart rate factor
(`:290-292`); E is an FP32 Adam master rounded to trits (`connected_update.rs:191`, B4 correction).
`UpdateMetrics` already logs `base_norm`, `applied_norm`, `opposed_momentum` (`connected_update.rs:27-37`).

**F4. Prior gradient-agreement data exists.** `probe-interference` (branch `exp/interfere`, commit
`3223a3e`, **not merged into main**) measured, on s6 at 98,304 anchors, cosine between wave gradient
sums of +0.02 to +0.05 and sign agreement 0.50-0.52 (`docs/HONEY-GROUPS.md:2024-2049`); the Adam first
moment's cosine with the next gradient is -0.01 (`:2141-2144`).

**F5. The cue-gap probe cannot build items past about 200 B.** `honey_cue_gap.generate((256,))` and
`((512,))` fail its own `validate` gap assertion (checked 2026-12-13): at most six filler clauses
(`honey_cue_gap.py:59`). Its `TARGET_GAPS` stop at 128 (`:16`). FLOWER-SPEC D4 asks for 256 and 512.

## Arm 1 — positive control for the probe [implemented]

**Assumption tested.** A1: the mirrored-twin cue effect returns a positive number at 48-512 B when, and
only when, a model uses the far cue.

**What the probe needs from a model.** Only the `hexweave score` contract that
`honey_rubric.run_score` wraps (`scripts/honey_rubric.py:374-392`): items `{id, family, context, good,
bad}` (`src/causal/connected_completion_score.rs:26-36`) in, `bits_good`, `bits_bad` per id out. The
effect is `E = mean over pairs of (m_A + m_B)/2`, `m = bits_bad - bits_good` (`honey_cue_gap.py:156-175`);
any context-independent continuation preference cancels between twins, so `E != 0` requires the
continuation's probability to depend on the one differing byte.

**Measured quantity.** `E(d)` with SE over pairs, on planted twins (`probe.jsonl` of the planted corpus):
context `#K<d-1 filler>=`, good `sigma(K)`, bad `sigma(K')`, twin swaps K and K'.

**Built.** `scripts/honey_planted_control.py` scores the planted twins with (a) `skipgram`, a task-blind
model trained on train.txt only: mixture of lag-j byte bigrams `P_j(y | x_{t-j})`, j <= 520, weighted by
bias-corrected mutual information (Miller 1955); (b) analytic oracles reading the cue up to reach R
(inf, 64 B); (c) a unigram. Test `tests/test_honey_planted.py`.

**Result (2026-12-13, CPU, about 1 min per corpus).**

| scorer | corpus | 8 B | 32 B | 48 B | 128 B | 512 B |
|---|---|---|---|---|---|---|
| skipgram | planted-mix-paired | +0.141±0.001 | +0.140±0.001 | +0.173±0.001 | +0.134±0.001 | +0.132±0.000 (60/60 pairs both right) |
| skipgram | planted-mix-unpaired | +0.000 | -0.000 | +0.001 | -0.000 | -0.000 |
| oracle-64 | either | +13.87 | +13.87 | +13.87 | 0.000 | 0.000 |
| blind | either | 0 | 0 | 0 | 0 | 0 |

Receipts: `work/probes/planted-control-planted-mix-{paired,unpaired}.json`.

**Decision table.**

| outcome | reading |
|---|---|
| paired > 0 at every d, unpaired ≈ 0, blind = 0 | **observed.** The probe's arithmetic and twin construction detect far-cue use up to 512 B and localise reach (oracle-64 drops to 0 above 64). A1 supported for the planted item set. |
| paired > 0 and unpaired > 0 | twin construction leaks the answer through a non-cue byte; probe invalid |
| paired ≈ 0 | probe or scorer broken; every null so far uninterpretable |

**Thresholds (pre-registered, met).** Paired: E > 0.1 bits and > 10 SE at each d. Unpaired: |E| < 0.05.

**Still open.** (i) honey_cue_gap's natural-text items cannot reach 256/512 (F5): extend its filler
grammar or use the planted twins for d > 128. (ii) A *hexweave* positive control: train the current
19-tile candidate on `planted-mix-paired` (arm 2, row A2). Until a hexweave checkpoint shows E > 0 on
planted twins, a hexweave null at 48+ B on natural text can mean "the architecture cannot" as well as
"the data did not pay".

## Arm 2 — oracle-credit ceiling on a planted task [corpus implemented; runs planned; Rust specified]

**Assumption tested.** A2: far lookup fails because of credit (what each tile's update is computed from),
not because of reach in the architecture (window rows, pooling, memory capacity B1).

**Task.** `scripts/honey_planted_corpus.py` [implemented]: record `#K<d-1 filler>=V<END>`, K one of 16
cue letters, filler i.i.d. over 16 disjoint letters, `V = sigma(K)` (pinned permutation) or uniform
(`--unpaired`), d uniform over `{8,32,48,128,512}`. Exact optimum `log2 5 + 4 + 4(d-1)` bits per record:
3.909 bpb (paired train) vs 3.935 context-blind; the 0.027 bpb gap is why the readout is the
decision byte, not bpb. Built: `work/corpora/planted-mix-paired` (manifest sha256 `96f02079…`),
`work/corpora/planted-mix-unpaired` (`a6b6c6bf…`), 4.2 MB each.

**Measured quantity.** Per d: decision-byte excess loss `X(d) = mean bits(V | context) - 0` on dev twins
(optimum 0, cue-blind 4 bits) and `E(d)` (arm 1 readout), at the final checkpoint and every 16k anchors.

**Arms (same 19 tiles, window 1024 so every d fits, 98,304 anchors, 2 seeds each).**

| arm | config delta from the flower run | credit | Rust |
|---|---|---|---|
| A0 decentralised | `route_training` learned, `credit_mode: lanes` | predicted local lanes (CONNECTED.md:490-493) | none |
| A1 today | as flower run (`sweep`, `anchor_exact`, history on) | exact chain, memory truncated (F2.1) | none |
| A2 exact, no memory | A1 + `connected.history: false` | full exact gradient (F2) | none |
| A3 exact through memory | A1 + `connected.exact_memory_grad: true` | exact incl. read-query adjoint | **new** |
| U | A1 on `planted-mix-unpaired` | control | none |

**Decision table (per d).**

| outcome | rules in | rules out |
|---|---|---|
| A2 (or A3) reaches X(d) < 1 bit, A1 does not | credit is the bottleneck at d; the memory-read truncation (A3 vs A1) or memory noise (A2 vs A1) is the cause | "architecture cannot reach d" |
| no arm reaches X(d) < 3.5 bits | reach/representation limit (B3 dilution 1/32 at 512, B1 2-position memory) | credit as the cause; stop credit work for this d |
| A0 ≈ A1 ≈ A2 all succeed | far lookup is learnable here; natural-text failure is data/signal (D4 "honest signal") | credit and architecture as causes |

**Thresholds.** "Reaches d": X(d) < 1 bit and E(d) > 1 bit on both seeds, U's E(d) within ±0.05, and
the arm difference > 2x seed spread. Predictions: B3 says gradient to a 512 B cue byte is 1/32 of the
row gradient, so A2 should reach 8-48 before 128-512; if A2 reaches 512 but not 128 the dilution law is
wrong.

**What "exact" already exists (answer).** anchor_exact under sweep is the true gradient for every visited
tile *of the loss with memory held fixed*; with history off it is the full gradient (F2). There is no
other full-backprop path: no adjoint through memory reads, through earlier waves' records, or through
detached section reads anywhere in `src/causal`.

**Rust change for A3 (specified, not implemented; default off, outside identity when off).**
1. `src/causal/connected_config.rs`: `connected.exact_memory_grad: bool` (serde default false,
   `skip_serializing_if`), run identity only when true; admission: `memory_kind: records`, `credit_mode:
   anchor_exact`, refuse `wave_passes > 1` (pass k+1 would differentiate a read of stale weights).
2. `src/causal/connected_retrieval.rs`: `read_traced` returning, beside the sum, the eligible records'
   normalised weights `a_j/A`, their `(input, output)` cosines and correction vectors (or indices into
   the frozen snapshot); `read_backward(trace, query, history_adjoint) -> query_adjoint` implementing
   `dh/dq = Σ_j (a_j/A) (c_j - h) ⊗ 3 (0.75 ∂cos(q,in_j)/∂q + 0.25 ∂cos(q,out_j)/∂q)` and the
   unit-clip Jacobian (zero where the clip is active). Records stay constants (their corrections are
   past adjoints; differentiating them is second order and out of scope).
3. `src/causal/connected_anchor.rs` (`Frame`): hold the read trace when the flag is on (bytes count into
   the wave activation estimate, `connected_tile_wave_admit.rs`).
4. `src/causal/connected_tile_wave_backward.rs:104-115` and `batch_backward` (`:246-252`): add
   `read_backward(...)` to `adjoint.upstream` (the query is the tile input) when the flag is on.
5. Parity test `src/causal/connected_exact_memory_contracts.rs`: (a) flag off is bitwise identical to
   today on the golden fixture (losses, tile hashes); (b) flag on: analytic tile gradient against central
   finite differences of the wave loss on a tiny geometry with a non-empty memory, relative error < 1e-3
   on 32 random coordinates per tile; (c) `read_backward` alone against finite differences of `read`.

**Cost.** Corpus and probe: CPU, < 2 min (done). Runs: 9 runs x 98,304 anchors, each bounded by the
flower config's 8 h wall cap; expected 2-4 GPU h each at window 1024 (no receipt yet: read from the
first run's log rows), so 18-36 GPU h total; A3 adds about 15% per run plus 1-2 days Rust + review.

**Build order.** (1) corpus [done] → (2) A1 and U, seed 7 (tells whether today learns any d) → (3) A2
seed 7 → (4) seeds 11 of the arms that moved → (5) A3 Rust, review, parity, then runs only if A2 beat A1
(A3 asks why) → (6) A0 last (needs a learned-route config, its own admission dry run).

## Arm 3 — gradient audit [planned; Rust probe needed]

**Assumption tested.** A3a: each tile's applied update points along the true descent direction
(cos > 0, well above wave noise). A3b: the embedding's trit steps agree in sign with the true gradient
(q well above 1/2).

**Definitions.** At checkpoint θ with saved optimiser state: `G_ref,t` = mean exact gradient for tile t
over a reference set of B_ref = 4,096 training positions (128 waves), computed by the trainer's own
backward with memory frozen at the checkpoint. For a fresh wave of N = 32: `g_t` its mean gradient and
`Δ_t` the update `apply` would commit (run on a scratch copy of masters and Adam moments). Report per
tile t and ring r ∈ {0,1,2} (centre, inner 6, outer 12):
- `c_grad(t) = cos(g_t, G_ref,t)` (wave noise), `c_upd(t) = cos(-Δ_t, G_ref,t)` (optimiser plus noise),
  `ρ(t) = c_upd / c_grad` (what Adam/clip/decay do to alignment);
- embedding: `q = P[sign(ΔE_k) = -sign(G_ref,E,k) | ΔE_k ≠ 0]` over master coordinates, and `q_trit`
  the same over coordinates whose trit flipped; also the reversal ratio (FLOWER-SPEC D5(a)).
Expected noise floor: with independent per-position gradients, `E[c_grad] ≈ sqrt(N/B_ref)·κ` for a
shared-direction fraction κ; F4's 0.04 wave-to-wave cosine implies κ ≈ 0.2.

**Decision table.**

| outcome | reading |
|---|---|
| c_upd ≈ c_grad > 3x shuffled baseline | updates are honest SGD steps; failure is elsewhere (reach or data) |
| c_grad > baseline but ρ < 0.5 | the optimiser chain (Adam, clip, rms cap, restart factor) destroys alignment: fix the update rule |
| c_grad ≈ baseline at N = 32 | waves are noise-dominated (as F4): raise effective batch (wave accumulation) before any credit arm |
| q ≤ 0.52 | E steps are sign noise; D5 evidence counters justified; q ≥ 0.6 argues against D5 urgency |

**Thresholds.** Shuffled baseline: the same statistic with G_ref from a disjoint reference set whose
labels (target bytes) are permuted. Pass: c_upd > 3x baseline SE above baseline on 3 checkpoints
(16k, 49k, 98k anchors) of 2 seeds.

**Exists vs to build.**
- Exists: the read-only checkpoint loader and tile-major backward of probe-attention
  (`connected_completion_probe.rs`, `tile_reverse.rs:129`); gradient folding and cosine/sign statistics
  in `probe-interference` (`exp/interfere` `3223a3e`: `connected_interference_fold.rs`,
  `connected_interference_stats.rs`), **not on main**; `restart::observe_gradient`
  (`connected_restart.rs:194`) sees each wave-mean gradient in training; `UpdateMetrics` norms.
- Build: (1) merge or port `exp/interfere` (review its untested contracts first, F4); (2) add
  `probe-gradient` mode: reference sum over `--reference-waves`, then one scratch `apply` per tile to
  get Δ (refuses any store fingerprint change, as `probe-rotation` does); (3) the E branch through
  `connected_update::apply_embedding` on a scratch copy; (4) ring index from `topology`.
- No training-time hook is needed; an in-trainer logger would perturb the queue's binaries.

**Cost.** CPU-feasible read-only: 4,096 positions forward+backward ≈ one 128-wave training interval;
from F4's probe, minutes per checkpoint on GPU, < 1 h CPU. 6 checkpoints ≈ 1-2 GPU h. Rust 1 day.

**Build order.** Port interference probe → add Δ via scratch apply → E branch → run on the flower run's
checkpoints (read-only, after the queue releases the GPU).

## Arm 4 — interference and dispatch [planned]

**(i) Dispatch MI.** Definition: `I(C; T) = H(T) - H(T|C)` with C the context class (source id of the
anchor's target byte; cue family when the anchor is a decision byte) and T the visited tile sequence
(or, per tile, the indicator "tile t updated by this anchor"). **From code (F1): for every sweep run
I(C;T) = 0 bits by construction**, and per-tile update indicators are all 1. So routing-as-dispatch
(LINEAGE §6.5) is untestable in the runs we use; the measurable dispatch in sweep runs is soft and
inside visits: `I(C; argmax-record of the memory read)` and `I(C; selective-head argmax bin)` from
probe-attention focus. For walk runs: I(C; route) at block granularity, from `connected_walk_telemetry.rs`
route logs joined with the block's majority source.
Decision: I(C; soft dispatch) < 0.05 bits → no specialisation exists, so S0's "no interference between
disjoint regions" cannot apply to tiles; > 0.3 bits → specialisation exists, test (ii) per region.

**(ii) Cross-source update cosine.** `cos(G_i,t, G_j,t)` for sources i ≠ j on each tile t, each G a
reference-size sum (B_ref = 4,096) restricted to positions of one source, against the same-source split
`cos(G_i,t, G'_i,t)` and a shuffled-source split. Interference = same-source minus cross-source cosine.
Table: cross ≈ same ≈ shuffled → sources share one direction, no interference (and no specialisation);
cross < 0 with same > 0 → destructive interference, motivates λ_i (D3) and per-source regions (D1);
cross ≈ shuffled < same → sources are orthogonal (capacity-sharing, not conflict).
Threshold: |same - cross| > 3 SE on 2 seeds' checkpoints.
Needs: arm 3's probe plus a position filter by source. The flower corpus writes no per-byte source map
(`scripts/honey_flower_corpus.py:226-242` keeps only shares); `render` is deterministic, so a sidecar
`spans.jsonl` (offset, length, source, family) can be emitted by re-rendering with the pinned seed
(script-only; verify by byte-identical train.txt sha256).

**(iii) Forgetting matrix.** `R_ij = E_i(θ_i) - E_i(θ_{i→j})`: cue effect on flower i's dev twins after
training on i, minus after continuing on flower j for the same anchors (D4 retention). Diagonal is 0;
row means are flower i's fragility. Needs: per-flower corpora (one source + its cue families each, via
`honey_flower_corpus.py --source` restricted), and per-family twin items (planted twins per family, or
honey_cue_gap at d ≤ 128). Decision: max R_ij < 2x seed spread → retention is not the problem;
R_ij > 0 with (ii) cross < 0 → interference explains forgetting; R_ij > 0 with (ii) cross ≈ 0 → it is
overwriting by drift (weight decay, restart), not conflict.
Cost: S flowers x (S-1) continuations x 2 seeds; at S = 3 and 32k anchors each, 12 runs of ~1 GPU h.

**Build order.** (i) is free for sweep (answered here) → spans sidecar → (ii) after arm 3's probe →
(iii) last (most GPU).

## Overall order and budget

1. Arm 1 [done]. 2. Arm 2 A1/U/A2 seed 7 (~9 GPU h). 3. Arm 3 probe port + read-only audit of the flower
checkpoints (~1 day Rust, ~2 GPU h). 4. Arm 2 seed 11. 5. Arm 4 (ii). 6. Arm 2 A3 (Rust) if A2 > A1.
7. Arm 4 (iii). No step starts a GPU job while the current queue runs.

## Assumption ledger

| # | belief the plan rests on | falsifying test | status |
|---|---|---|---|
| L1 | The twin cue-effect probe detects far-cue use at 48-512 B | arm 1: positive control vs unpaired | **supported** on planted twins (arm 1 table); **falsified** for honey_cue_gap's own items above ~200 B (F5) |
| L2 | Tile path depends on context (routing = dispatch) | read the route code | **falsified for sweep runs** (F1, CONNECTED.md:819-833) |
| L3 | anchor_exact is the true gradient | code read + FD parity | **supported** with memory held fixed (F2); no path through memory reads |
| L4 | Memory can carry a cue past 2 positions | B1 log check | **falsified** (FLOWER-SPEC.md:78-82) |
| L5 | Far failure is credit, not architecture | arm 2 A1 vs A2 vs A3 | untested |
| L6 | Gradient reaches far window rows | probe-attention `grad_share` > 32 B | untested on planted task; tool exists (CONNECTED.md:1443-1470) |
| L7 | Applied tile update aligns with the true gradient | arm 3 c_upd | untested; wave-to-wave cosine 0.02-0.05 (HONEY-GROUPS.md:2028-2036) suggests noise-dominated waves |
| L8 | Adam moment predicts the next gradient | telemetry | **falsified** at wave 32 (cos -0.01, HONEY-GROUPS.md:2141-2144) |
| L9 | E's trit steps are sign-consistent (reversal ratio < 1/2) | arm 3 q, reversal instrument | untested (FLOWER-SPEC.md:88-92) |
| L10 | Paired cue examples teach cue use (mix20) | unpaired control | **falsified** (RESEARCH-PROGRAM-2026-12.md:24-27, :46) |
| L11 | The 32 B cliff is log_spans pooling | nopool95 | **falsified** (RESEARCH-PROGRAM-2026-12.md:15) |
| L12 | Oracle keys suffice for far lookup on copyfar/bind | oracle-key arm | **falsified** (HONEY-GROUPS.md:2110) |
| L13 | bpb is a usable far-lookup readout | optimum vs blind gap | **falsified**: copyfar 3.5% far bytes (HONEY-GROUPS.md:2086-2089); planted-mix 0.027 bpb gap |
| L14 | Per-source regions raise capacity S-fold (P1) | E(d) knee vs C | untested; false by construction at C=32 (B1) |
| L15 | Sources interfere on shared weights | arm 4 (ii) | untested |
| L16 | Training other flowers forgets flower i | arm 4 (iii) | untested |
| L17 | 2 seeds x 60 pairs detect ≥ 0.1 bit at ≥ 48 B | SE of far cells | **supported** (FLOWER-SPEC.md:98-99) |
| L18 | K > 1 wave passes give more learning per anchor | K=1 x Kη control | untested (CONNECTED.md:1026-1036) |

## Open decisions for the owner

1. A0 (decentralised lanes) needs a learned-route config on the planted task; keep it, or drop it since
   no current run uses lanes?
2. Arm 3 depends on the unmerged `exp/interfere` probe: merge it (with its untested contracts reviewed)
   or port only the fold/stats files?
3. Extend honey_cue_gap to 256/512 B natural-text items, or accept planted twins as the d > 128 readout?
4. Arm 2 window: 1024 (cheaper, fits 512) vs the flower run's 4095 (matched geometry, ~4x cost).

## Owner decisions 2026-12-12 (evening)
- Planted-corpus arm approved: paired and unpaired twins, seeds 7 and 11, 98,304 anchors each, window 1023,
  otherwise identical to `honey-flower-cross-k1-98k-20261213` (fp32, sweep, anchor_exact, binary 7431e344).
  Queue `hexweave-gpu/work/core-runs/queue-20261215.ps1` (Task Scheduler `hexweave-queue-20261215`), chained after queue-20261214.
- Arm 4: port only the measurement files from `exp/interfere`, not the whole branch.
- Keep a context-dependent routing arm (learned-route config) so dispatch can be measured at all.
