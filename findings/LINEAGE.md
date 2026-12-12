---
type: finding
date: 2026-12-12
scope: lineage from ternary-memory research to hexweave-gpu and honey-world
---

# Lineage: from ternary memory to today's mechanisms

Paths are relative to `C:\Users\atooz\Programming\`. Dates come from `git log --reverse` or, for
the unversioned `ternary-memory-research`, file mtimes. The earliest origin found is
`trits-memory-inference` (first commit 2026-09-14). Nothing older matching ternary, trit or
"ternary memory" was found under `Programming\`. "F" in "F-inspired" is **arm F** of
`ternary-routing-research`: "nonmonotonic routing plus continuous curves"
(`ternary-routing-research/DECISIONS.md:31,45,180`).

## 1. Timeline

| # | Stage | Date | Path | Mathematical object |
|---|---|---|---|---|
| S0 | Trit operator algebra and dispatch | 2026-09-14 | `trits-memory-inference/research/` | Functions `S^k→S` reachable by a payload `W∈S^k` under `N` tables `f:S×S→S` |
| S1 | Two-region memory | 2026-09-14 | `trits-memory-inference/research/region-memory.md` | Descriptor `D` and payload `P`; bit-cost ledger `H_b(d)+d` |
| S2 | BitNet-style ternary GEMM and routing | 2026-09-16 | `ternary-memory-research/experiments/bitlinear.py` | `W̃=clip(round(W/γ),−1,1)` with STE; `y=γ·Σ W̃x` |
| S3 | FlowTrit / NaviTrit traversal | 2026-09-16 to 09-18 | `ternary-memory-research/research/deep-dives/03,…,23` | Fixed point `s*=D_θ(x∣s*)`; per-token hop or EXIT over a tied ternary block |
| S4 | B/C/D/F routing arms | 2026-09-24 to 09-27 | `ternary-routing-research/DECISIONS.md` | Stay/forward vs. backward routing × menu vs. continuous curves |
| S5 | Nonmonotonic C/F lab | 2026-10-09 | `nonmonotonic-training-lab/` | Training framework for the C/F arms |
| S6 | Hexweave hex mesh, sign-evidence trits | 2026-10-27 | `hexweave/` and `hexweave-gpu/src/ternary.rs` | Axial mesh with `1+3r(r+1)` tiles; saturating i16 sign evidence with threshold moves |
| S7 | Connected local credit (v1 to v5.4) | 2026-11-04 onward | `hexweave-gpu/src/causal/CONNECTED.md` | FP32 latent masters with Adam; trit = threshold(latent); predicted corrections; 32-record memory |
| S8 | HONEY groups and probes | 2026-11-28 to 12-12 | `hexweave-gpu/docs/HONEY-GROUPS.md` | Freeze rule on `settled`; Lambert plasticity; `log_spans`; `wave_passes K` |
| S9 | honey-world StepJEPA | 2026-12-10 | `honey-world/src/honey_world/model.py` | FP32 transformer rollout with an EMA cosine latent loss; no trits |

## 2. Formal definitions per stage

**S0, operator algebra and dispatch.** `S={−1,0,+1}` with `−1<0<+1`, AND = min, and
`bal(n)=((n+1) mod 3)−1` (`trits-memory-inference/research/operator-reference.md:17,23,63`).
A per-element operator is `f:S×S→S`, and there are `3^9=19683` of them
(`research/table-space.md:43`). A function is a payload `W∈S^k` under one table, identified by
its output signature on all `3^k` inputs (`table-space.md:48`). A family has at most `3^k` members
(`table-space.md:50`).
- **Theorem (matched storage).** Charging the `m` mode trits to storage gives
  `N·3^(k−1) ≤ 3^k`, so parity is the ceiling (`table-space.md:24`,
  `expressiveness-proof.md:240-242`).
- **Runtime accounting.** `N` greedy tables reach exactly `N·3^k`, with families pairwise disjoint
  (`table-space.md:132`).
- **Per-block dispatch.** The count is bounded by `N^(k/g)·3^k` and is exact for the sum and mod-3
  accumulators. Interference is "structurally impossible" (`per-block-dispatch.md:16-18`).

This is the only stage whose claims are exhaustive, script-checked theorems.

**S1, two-region memory.** Memory is a descriptor region `D` plus a payload region `P`
(`region-memory.md:20`). A mask plane plus a sign plane cost `1+d` bits per weight, against
entropy `H_b(d)+d` (`region-memory.md:60,80`). Rank access costs 0.063 bits per weight of
directory (`region-memory.md:82`). Only identity and sign flip commute with an input scale, and an
undecoded sign region costs `rows+columns` bits (`region-memory.md:146`). Zero means "unknown" in
the logic family and "contributes nothing" in the numeric family (`region-memory.md:159`).

**S2, ternary GEMM.** Weights are quantised as
`γ=mean|W|` and `W̃=clip(⌊W/(γ+ε)⌉,−1,1)` (`deep-dives/01-…:50-51`;
`experiments/bitlinear.py:50-52,60-62`). The STE is `w_q=w_s+(W̃−w_s).detach()`
(`bitlinear.py:55,64`), and activations use 8-bit absmax (`bitlinear.py:78-82`). The loss is task
cross-entropy and the latent FP weights are trained by the optimiser.
**What changed from S0/S1:** the trit is now a *numeric* weight from a quantiser. The S0 algebra
(min/max, mod-3, dispatch tables) is not used.

**S3, recurrent and traversal models.** FlowTrit seeks `s*=D_θ(x∣s*)`, assuming a unique stable
fixed point (`deep-dives/03-…:39,43`). NaviTrit: at each hop a token picks one tile or EXIT
(`experiments/unified_scaling/navitrit_traverse.py:8`). It mixes `K` LoRA/FiLM adapters by path
state (`:12,60-63`). Value exit continues iff predicted gain > `λ` nats (`:81-82`), trained with
Huber loss on measured gain (`:85`). Outcome as stated in the README: "The non-monotonic traversal
thesis is not supported at this scale" (`ternary-memory-research/README.md`, table, last row).

**S4/S5, arms B/C/D/F.** NO FORMAL STATEMENT FOUND beyond a design table. Routing is
monotonic or nonmonotonic, and activations are a family menu or continuous learned curves
(`ternary-routing-research/DECISIONS.md:43-52`). The training estimator is policy gradients for
routes and curves (`DECISIONS.md:197-199`).

**S6, hexweave mesh and evidence trits.**
- **Mesh.** A radius-`r` mesh has `1+3r(r+1)` tiles with at most six neighbours
  (`hexweave/docs/ARCHITECTURE.md:43`).
- **Route credit.** Routes use a score-function term with detached loss advantage
  (`ARCHITECTURE.md:62-64`). Full F-style per-token routing is not implemented
  (`ARCHITECTURE.md:56-57`).
- **Evidence update** (`hexweave-gpu/src/ternary.rs:156-195`). Let `e_i∈ℤ_{i16}`. Then
  `e_i ← sat(e_i − sign(g_i))`. If `|e_i| ≥ θ`, then `w_i ← clip(w_i+sign(e_i),−1,1)` and
  `e_i←0`.

  This is a genuinely ternary, memory-bearing write rule, a counter per trit. It survives only
  for the shared embedding (`src/causal/shared.rs:293`) and for one tile path with `θ=1`
  (`tile.rs:251`).

**S7, connected local training (the current hexweave-gpu path).**
- **State per tile.** Packed trits `w∈S^n` (`ternary.rs`) plus an FP32 latent `ŵ∈ℝ^n` and Adam
  moments `(m,v)` (`connected_adam.rs:8-21`). The latent is initialised to the trit values.
- **Update.** `m←0.9m+0.1g`, `v←0.999v+0.001g²`, and
  `Δ=−η·(m/b₁)/(√(v/b₂)+10⁻⁸)` (`connected_adam.rs:103-107`). The whole `Δ` is scaled by one
  gain times trust and by a norm cap (`CONNECTED.md:158-163`). Then `ŵ←decay(ŵ)+Δ` and a projection
  run (`connected_update_scale.rs:46-47`).
- **Commit to trits.** `w_i=trit(ŵ_i)`, with `trit(x)=+1` if `x>0.5`, `−1` if `x<−0.5`, and `0`
  otherwise (`connected_adam.rs:114-118`; `connected_update_scale.rs:51`). This is BinaryConnect-
  style latent quantisation with a fixed, unscaled threshold. It is not S2's `γ`-scaled absmean.
- **Precision views.** Fp32, Fp4 and Ternary exist (`connected_precision.rs:14-16`). The Ternary
  scale is `mean|ŵ|` (`:115-118`). MXFP4 is block-32 E2M1 with an E8M0 scale after a Hadamard
  transform (`mxfp4.rs:1,8`; `connected_precision.rs:97`). In the Fp32 and Fp4 views the forward
  reads float views of the masters (`connected_store.rs:303-323`).
- **Tile map.** The FFN is `DOWN(σ(Gx)⊙c(Ax))`. The curve `c` is piecewise linear on knots at
  −2, 0 and 2, with per-channel offsets `0.25·w_CURVE` plus controls. It is clamped (slope 0)
  outside `[−2,2]` (`ffn.rs:36,223-257`).
- **Credit.** `credit_mode ∈ {lanes, anchor_exact, anchor_predicted, hybrid}`
  (`connected_config.rs:15-21`). `anchor_exact` means tiles step on the true reverse-mode
  gradient of the anchor's cross-entropy along the route (`docs/HONEY-GROUPS.md:16-17`). `lanes`
  uses predicted corrections `ν_k·trust_k·p` with
  `trust=clamp(E[p·t̂]/E[p·p],0,1)` (`CONNECTED.md:176-190`).
- **Memory.** FIFO of `capacity=32` records by default, admissible range 8..64
  (`connected_config.rs:174,232`; `connected_signal.rs:90-98,164-168`). Records age out after 64
  epochs (`connected_signal.rs:13`). A read is a kernel-weighted mean
  `r(x)=unit_clip(Σ_j a_j c_j / Σ_j a_j)` with
  `a_j=exp(3·s_j)·π_j·λ_j/(1+age_j)` and `s_j=0.75cos(x,in_j)+0.25cos(x,out_j)`.
  Provenance is `π∈{1, 0.25, 0.125}` for observed, predicted and self-generated records, and
  locality is `λ∈{1, 0.75}` (`connected_retrieval.rs:100-131`). Eligibility requires age ≤ 64,
  source-revision lag ≤ 8 and shared lag ≤ `lag` (`:141-150`).

**S8, newest mechanisms.**
- `log_spans(L)` partitions `[0,L)` backward with `width(dist)=max(1,⌊dist/16⌋)`, about 95 rows
  for 4095 B (`connected_landmark.rs:88-103`). Row count grows as about `16·ln(L/16)`.
- **Lambert plasticity.** `p=min(W₀(e·d/bar),4)` with drift
  `d=‖ema_in−ref‖/‖ref‖` (`connected_plasticity.rs:13-19`; `connected_tile_signal.rs:83-84`). The
  reference chases at `min(1,p/64)` (`connected_plasticity.rs:10,31`), and the local-rate factor
  is `max(p, floor)` (`connected_restart.rs:151`).
- **Lambert gain.** `gain=clip(exp(sign(u)W₀(|u|)),0.25,4)`, with `u=6(0.75ema+0.25q)` and
  `q=0.5cos+0.5clip(1−MSE/MSE₀,−1,1)` (`CONNECTED.md:144-150`).
- **wave_passes K.** K Gauss-Seidel passes of forward, readout and backward on the same windows
  (`connected_tile_wave_passes.rs:70-138`). The doc states "Untested: any quality effect"
  (`CONNECTED.md:1022-1023`).
- **Heat.** `h_i←0.9576·h_i` for every tile on each checkout, then `h_id+=1`, a half-life of about
  16 checkouts (`connected_store_paging.rs:9-10,71-73`). The coldest idle tile is evicted
  (`:78-84`).
- **Flower corpus.** Each episode is a cue, a gap and a decision. The gap is
  `G=⌊exp(U(ln a, ln(b+1)))⌋`, log-uniform (`scripts/honey_flower_families.py:33-35`). With
  `--cross` the source switches mid-gap. The re-reference reach is ≤ 2800
  (`scripts/honey_flower_corpus.py:1-5,18`).

**S9, honey-world StepJEPA.**
- **Rollout.** `z_0=B(e(prompt))_last`. Then `u_t=z_t+P(z_t)` and
  `z_{t+1}=B([e(prompt),u_0..u_t])_last` (`model.py:133-143`).
- **Halting.** `h_t=σ(H z_t)` with weights `ω_t=h_t∏_{s<t}(1−h_s)` and readout
  `ẑ=Σω_t z_t` (`model.py:145-153`).
- **Loss.** `L=CE(ans)+λ_J·L_J+λ_C·L_C+λ_LM·L_LM` (`train.py:64`).
  - `L_J=mean_k[1−cos(z_k, sg(B_EMA(step_k)))+0.1·mean relu(1−std(z_k))]` (`model.py:274-287`).
  - `L_C=relu(cos(z_a,z_b)−0.2)` (`model.py:289-295`).
  - The EMA decay is 0.99 (`model.py:19,121-124`), and the optimiser is AdamW (`train.py:32`).
- No ternary state, memory or hex structure exists here (grep of `honey_world/*.py`: none).

## 3. Kept, changed, dropped

| Ternary-memory property | Status in hexweave-gpu today |
|---|---|
| Trit domain `S` as storage | **Kept** as packed 2-bit codes (`src/ternary/AGENTS.md`, `from_packed`) and add/sub/skip kernels |
| Trit algebra (min/max, mod-3, swaps, dispatch tables) | **Dropped** after S0. No runtime operator table exists |
| Matched-storage theorem `N·3^(k−1)≤3^k` | **Dropped**. No capacity accounting for tiles, memory or modes |
| Two-region memory (`D` makes `P` actionable) | **Changed** into paging metadata and a 32-record correction memory. The `D`/`P` cost ledger is not computed |
| Trit write rule (evidence counter, threshold) | **Vestigial**: embedding and one tile path only (`shared.rs:293`, `tile.rs:251`) |
| Tile learning | **Silently replaced** by FP32 latents + Adam, then `trit(x)` at ±0.5 (`connected_adam.rs:103-118`) |
| `γ`-scaled ternary (S2) | **Changed**. Training commits unscaled trits. `γ` survives only in the audit view (`CONNECTED.md:84-88`) |
| Ternary forward | **Optional**. Studies since 2026-11-04 run FP32 or FP4 forwards (`CONNECTED.md:54-60`) |
| Retrieval | **Replaced** by softmax-like kernel attention over records (`connected_retrieval.rs:108`). No guarantee is stated |
| Interference bound | **Dropped**. S0 proved no interference for dispatch. Memory has FIFO eviction and no bound |
| Attention | **Added** (Q/K/V/O per tile, `hexweave/docs/ARCHITECTURE.md:62`). honey-world is a plain transformer |

**Vestigial counters.**
- `trit_transitions` counts coordinates where the committed trit changed:
  `δ_i=sign(w_i^new−w_i^old)≠0`. `trit_reversals` counts those with `δ_i=−δ_i^last`
  (`connected_store_tracking.rs:29-43`). Under Fp32 and Fp4 forwards they measure a sign-threshold
  shadow of the masters that the forward does not read, so they are diagnostics without a model
  role.
- `knot_overflow` is `#{active channels: |z|>2}/#active` (`ffn.rs:22-31`). It is the share of FFN
  pre-activations in the zero-slope saturated region. It is unrelated to trits.

**Experiments without a stated hypothesis about the mathematics.**
- `wave_passes` ("Untested", `CONNECTED.md:1022`).
- `log_spans`: the width law has no derivation, only a description (`connected_landmark.rs:88-89`).
- Lambert plasticity: labelled "EXPERIMENT" (`connected_plasticity.rs:1`). It was measured not to
  cool (`HONEY-GROUPS.md:20-22`).
- Retrieval constants 3, 0.75/0.25 and the provenance weights.
- The heat half-life of 16.
- The flower `--cross` arm.

HONEY-GROUPS does pre-register failure hypotheses for many arms (`HONEY-GROUPS.md:874-879,994`).
These are empirical hypotheses, not propositions about trit capacity or retention.

## 4. Rigor audit of named metaphors

| Name | Actual definition | Status |
|---|---|---|
| honey / HONEY | Acronym for a hex architecture (`honey/README.md:1`) | Defined as a label only |
| flower corpus | Cue / log-uniform gap / decision episodes (`honey_flower_families.py:33-35`) | Defined |
| cross-pollination | `--cross`: the gap text switches source mid-gap (`honey_flower_corpus.py:1-4`) | Defined as data, with no stated effect hypothesis |
| weight-swap | Owner forecast: "region-held learned prediction of the next … tile set's transformations … swapped across groups" (`HONEY-GROUPS.md:2146-2149`) | **Undefined**. No equation, no code |
| cooling swap / Frozen | Freeze the top tiles by `settled=(adv_unvisited−adv_visited)/‖g‖_ema` (`HONEY-GROUPS.md:53-66`) | Defined, gated on a noise check |
| heat | Exponentially decayed visit count with `γ=0.9576` (`connected_store_paging.rs:9,71-73`) | Defined |
| plasticity | `min(W₀(e·d/bar),4)` as an LR multiplier (`connected_plasticity.rs:13-19`) | Defined. The interpretation as "plasticity" is unsupported: it rises with input drift, not with loss |
| trust | Least-squares shrinkage slope `clamp(E[p·t̂]/E[p·p],0,1)` (`CONNECTED.md:186-187`) | Defined |
| gains | Lambert-shaped bounded multiplier (`CONNECTED.md:144-150`) | Defined. Its choice of `W₀` is unmotivated |
| knot | Curve knots at −2, 0, 2. Overflow is the saturated share (`ffn.rs:22-31,243-257`) | Defined |
| pulse | Detached recurrent vector between examples (`hexweave/docs/ARCHITECTURE.md:66-67`) | Defined only in prose |
| far lookup / honest signal | Owner principle (memory note). Measured by probes, not by an equation | **Undefined** as a quantity |
| step token (honey-world) | `z+P(z)` (`model.py:138`) | Defined |

## 5. Input-to-output maps today

**hexweave-gpu, one `anchor_exact` training anchor (one tile-order wave of 1 anchor).**

`x∈{0..255}^L → y∈{0..255}`

1. `R = rows(E, conv, log_spans(L))`: embed, then pool to about `16·ln(L/16)` rows
   (`connected_landmark.rs:90`).
2. `h_0 = R_last`; the route is `π=(9, t_1..t_{≤3})` (`connected_anchor.rs:103,105`).
3. `h_{k+1} = norm(h_k + Attn_{t_k}(h_k, R) + FFN_{t_k}(h_k; c, r(h_k)))`, with weights `w=trit(ŵ)`
   or a float view, and `r` the memory read.
4. `ℓ = CE(softmax(E^T h_K + b + log p_unigram), y)`.
5. `g = ∂ℓ/∂ŵ` by the exact adjoint (STE through `trit`).
6. `ŵ_t ← decay(ŵ_t) + clip_norm(gain·trust·p_t·Adam(g))` (`connected_update_scale.rs`;
   `connected_restart.rs:151`).
7. `w_t ← trit(ŵ_t)`, and the counters update.
8. Publish the record `(in,out,history,correction)` to the FIFO-32 memory.
9. Route parameters step on `(ℓ−baseline)·∇log π`.

**honey-world, one step.**

`z_t ↦ u_t=z_t+P(z_t) ↦ z_{t+1}=B([e(p),u_0..u_t])_{last} ↦ (h_{t+1}=σ(Hz_{t+1}), LM(z_{t+1}))`

The training signal is `CE(answer(Σω z)) + λ_J(1−cos(z_{t+1}, sg B_EMA(step_{t+1}))) + …`.

## 6. Propositions that would reconnect to the foundations

1. **Memory capacity vs. reach.** Claim: a FIFO of `C=32` records with age cap 64 that is written
   once per anchor cannot serve a cue at gap `G` once `G > C·(anchors per publish)`. Retrieval
   success at gap `G` is ≤ `𝟙[G ≤ C·τ]` before any learning effect.
   *Test:* on the flower corpus, bin probe accuracy by `G` (`GAP_BINS`), and sweep `C∈{8,32,64}`.
   The predicted knee is at `G≈C·τ`. A knee that does not move with `C` falsifies "the memory is
   the far-lookup path".
2. **Row-resolution law for `log_spans`.** With width `⌊d/16⌋`, a byte at distance `d` shares a
   row with about `d/16` others. If reads are mean-pooled, the cue's signal is diluted by
   `≈16/d`. *Prediction:* the logit gain from the cue falls as `1/d` beyond `d=16`.
   *Test:* `probe-attention` gradient by distance; compare the fitted exponent with −1.
   Replacing the pooling with an argmax pointer should flatten the curve.
3. **Kernel retrieval as a ternary-memory read.** S0 shows `N` disjoint injective families give
   exact recall. Under `a_j=exp(3s_j)`, the softmax temperature `1/3` with cosines in `[−1,1]`
   bounds the max-to-uniform weight ratio by `e^6≈403`. With `C=32` distractors, the target
   share is ≤ `403/(403+31)`. When similarities are near-uniform it is close to `1/32`.
   *Test:* log the effective number of records `(Σa)²/Σa²` per read. A value near 32 shows that
   the read averages rather than recalls.
4. **Trit stability of the latent quantiser.** Under Adam with step about `η` and the threshold
   0.5, a coordinate flips only after about `0.5/η` aligned steps. *Prediction:*
   `trit_reversals/trit_transitions → 1/2` if gradients are sign-random (measured cosine −0.004,
   `HONEY-GROUPS.md:2142-2144`), and the ratio is well below 1/2 if learning is consistent.
   *Test:* plot the ratio by tile. Compare it against the S6 evidence rule at the same `θ`. That
   rule *is* a counter memory, so it gives an exact baseline.
5. **Does dispatch capacity exist in tiles?** Restate S0 for tiles. The question is whether `N`
   tiles with shared `E` reach more distinct functions than one tile of `N×` width at matched
   trits. *Test:* count distinct output signatures (argmax byte) over a fixed probe set for routed
   paths vs. a monolithic tile. Equal counts falsify routing-as-capacity.
6. **honey-world has no ternary content.** It cannot inherit any S0 to S2 property without
   `W̃`-quantised layers. *Test:* swap `nn.Linear` for the S2 `bitlinear` and check whether the
   JEPA latent quality metric survives (pre-register Δ ≤ 0.05).

## Summary

The origin, `trits-memory-inference` (2026-09-14), is rigorous finite mathematics. It contains the
three-state operator algebra, the matched-storage parity theorem `N·3^(k−1)≤3^k`, exact runtime
dispatch counts, and a "no interference" result. On 2026-09-16 the line switched to BitNet-style
numeric trits (`γ`-absmean plus STE). From then on the trit was a quantisation format, not a memory
algebra; none of S0's theorems was carried forward.

Hexweave (2026-10-27) briefly had a genuinely ternary memory-bearing write rule: saturating i16
sign evidence with threshold moves. In the current hexweave-gpu path that rule survives only for
the embedding. Tile learning is FP32 latent masters with Adam, committed to trits by an unscaled
fixed ±0.5 threshold. Since 2026-11-04 the forward is often FP32 or FP4 anyway, so
`trit_transitions` and `trit_reversals` count flips of a shadow the forward does not read.
`knot_overflow` is the saturated-curve share, unrelated to trits. Retrieval is kernel attention
over a 32-record FIFO with hand-set constants and no capacity or recall statement. honey-world is
an FP32 transformer with a JEPA loss and contains no ternary content at all.

The biggest rigor gaps:
1. No capacity or interference bound for the 32-record memory, measured against the needed reach
   (gaps up to 2800 bytes).
2. No derivation for `log_spans` (its `≈16/d` dilution), retrieval constants, heat or Lambert
   laws. `wave_passes` was shipped "untested".
3. "Weight-swap" and "far lookup / honest signal" are undefined as quantities.
4. "Plasticity" rises with input drift, not with loss.

Section 6 gives six falsifiable propositions, each with a test, that would reconnect the current
experiments to the ternary foundations.
