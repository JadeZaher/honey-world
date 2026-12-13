# Flower spec: formal definitions (owner grilling 2026-12-12)

Notation follows LINEAGE.md. Terms are defined here as quantities; a later doc that uses a term
must use it in this sense or define a new symbol.

## D1. Flower
A flower is a pair `F_i = (D_i, M_i)`, i = 1..S:
- `D_i`: a distribution over byte windows `x ∈ {0..255}^n` from source i, carrying its own cue
  families `C_i` (cue word c, decision word y(c), gap g ~ LogUniform[g_min, g_max]).
- `M_i`: source i's own memory region, a FIFO of capacity `C_i` records `r = (k, v, age, tile)`.
  Writes from an anchor drawn from `D_i` go only to `M_i`. A read from any anchor queries every
  region: `h = Σ_j β_j(x) · Read(M_j, q)`, with `Read` the existing kernel read
  (`connected_retrieval.rs:108`) and `β_j` a source-gate (fixed `1/S` in the first test).
- The model is told the source of each training byte (source id per span). At evaluation it is not.

## D2. Gain-driven interleaving (sampling)
Anchors are drawn from the mixture `Σ_i π_i(t) D_i`. Every `T` anchors:
`π_i(t+1) ∝ max(ε, G_i(t))`, with `G_i(t) = L_i(t−T) − L_i(t)` the drop in held-out loss
(or rise in cue effect) on a dev split of `D_i`, and floor `ε` so no source starves.
This is a non-stationary bandit over sources; the control is fixed `π_i = 1/S`.

## D3. Anchor time on the weights (owner's definition)
The application of the optimiser's transformation to the trained weights, carrying the byte signal of the
interleaved sources:
`w_{t+1} = w_t − η · Adam_t( Σ_i λ_i(t) · g_i(t) )`, repeated K times per anchor batch
(`wave_passes`), where `g_i(t)` is the exact gradient from bytes of source i in the batch and
`λ_i(t)` is source i's gradient weight.
- `π` (how often a source is sampled) and `λ` (how strongly its gradient is applied) are separate
  controls, set by mechanisms and conditions.
- **Rigor note:** Adam normalises the update by `√v̂`, so a global scale on λ cancels. Only the
  ratios `λ_i/λ_j` matter, and only within the same parameters. With `K` passes, effective tile
  movement per batch ≈ `K·η` (review M1), so every K>1 arm needs a K=1, K×η control.

## D4. Success
Two numbers, both on 2 seeds against matched plain and unpaired controls:
- **Reach:** `E(d)` = mirrored-twin cue effect in bits at gap `d ∈ {48, 80, 128, 256, 512}` B,
  on cue words unseen in training, averaged over flowers.
- **Retention:** `R_i = E_i(after own phase) − E_i(after training on the others)`, the forgetting
  of flower i's cue effect. Continual learning means `R_i ≈ 0` while `E(d)` rises.
Pass bar unchanged: beats both controls by more than 2× seed spread, no loss at 4–24 B.

## Predictions to state before running (from LINEAGE §6)
- P1 (capacity): per-source regions multiply total capacity by S without crowding, so the `E(d)`
  knee should move from about `C·τ` to `S·C·τ` positions. If it doesn't move, the memory is not the
  far-lookup path.
- P3 (recall vs averaging): log effective records per read `(Σa)²/Σa²` per region. Per-source
  regions only help if it falls well below the region size.
- D2 vs fixed π: gain-driven sampling should raise the worst-flower `E(d)`, not the mean.

## D5. Evidence-stepped application (owner grilling 2026-12-12)
Applies to the shared embedding E and to memory records r ∈ M_i. Tiles keep Adam (D3).
For each ternary coordinate k (embedding entry or record entry), per anchor:
```
s_k = Σ_{b ∈ bytes} λ_{src(b)} · ρ_{ring(b)} · w(d_b)^γ · (−g_{k,b}) / σ_g     combined signal
c_k ← (1 − 1/(16+age_k)) · c_k + G_tile · f_θ(s_k)                              persistent evidence
if |c_k| ≥ θ:  e_k ← clip(e_k + sign(c_k), −1, 1);  c_k ← 0                     trit step
```
- **Axes:** gradient magnitude |g| (dropped by today's sign rule), distance correction w(d)^γ
  (γ=1 exactly undoes the B3 dilution 1/w), source weight λ_i (D3), ring weight ρ_r (tile/ring of
  origin). σ_g = running RMS of g, needed because, unlike Adam, nothing here is scale-free.
- **Decay:** the Lambert age decay `1+age/16` (CONNECTED.md:154) as the counter's forgetting rate.
- **Curve f_θ:** a learned monotone piecewise-linear map (arm-F curve lineage), f(0)=0, odd.
  Its knots are fitted to the held-out loss change after steps (credit signal still to be fixed: open).
- **G_tile:** the existing Lambert gain `clip(exp(sign(u)·W0|u|), 0.25, 4)` of the tile that produced the gradient.
- **Control is a special case:** f = sign, G = 1, γ = 0, λ = ρ = 1, no decay, reset each step, θ = 1
  reproduces today's `Shared::apply` exactly (shared.rs:287, ternary.rs:157). A parity test must check this.
- **Ternary records:** making M_i entries trits under D5 puts memory in scope of the S0 capacity
  theorem: N records of k trits store ≤ 3^k distinct values each, and S0's dispatch result gives zero
  interference between disjoint regions. That is a provable statement about D1, not a hoped-for one.
- **Predictions:** (a) trit reversal ratio for E falls well below ½ (today's rule should sit near ½);
  (b) far cue effect E(48–128) rises with γ>0 against γ=0 at matched step count;
  (c) with decay on, R_i (retention) beats reset-each-step.
- **Decided 2026-12-12:** f_θ knots train on delayed held-out loss change (T anchors after a step)
  plus a reversal penalty (shrink drive where a step is undone within T); γ fixed at 1 (arms γ∈{0,1});
  ρ_r = the producing tile's existing trust_k (CONNECTED.md:188).

## Derived bounds (from code, no runs needed) — 2026-12-12
- **B1 memory reach.** Sweep publishes 19 records per position (one per tile) into a FIFO of C=32,
  so memory holds ⌈32/19⌉ = 2 positions. Logs agree exactly: `mean_lag 1.4`, `lag_max 2`. Memory
  cannot carry a cue past 2 positions in any current run. D1 regions at C=32 inherit the same bound
  (each region still holds 2 positions of its own source), so **D1 must change the write rate
  (e.g. 1 record per position or per word) or the capacity**, or prediction P1 is false by construction.
- **B2 retrieval share.** `a_j = exp(3 s_j)`, s ∈ [−1,1] ⇒ target share ≤ e⁶/(e⁶+31) ≈ 0.93 against 31
  distractors, → 1/32 as similarities flatten.
- **B3 row dilution.** A log_spans row at distance d mean-pools w = max(1,⌊d/16⌋) bytes, so the
  gradient reaching any single byte of that row is 1/w of the row gradient (linearity of the mean):
  1/3 at 48 B, 1/5 at 80 B, 1/8 at 128 B, 1/32 at 512 B.
- **B4 CORRECTION 2026-12-13 (found while implementing D5, hexweave-gpu 2b26026):** the text below
  is true only of the core/legacy path (`credit::apply_shared`). On the connected path, which every
  current run uses, E is trained by an FP32 Adam master rounded to trits
  (`connected_update::apply_embedding`). So "today's rule" for D5 comparisons is Adam, the sign rule
  is the D5 parity reference only, and prediction (a)'s "today sits near ½" is unverified until the
  reversal-ratio instrument reports.
- **B4 embedding update (legacy path only).** E is not trained by Adam. `Shared::apply` (`hexweave-gpu/src/causal/shared.rs:287`)
  calls the ternary evidence rule with a fresh counter and threshold 1 (`src/ternary.rs:157-195`):
  `e_k ← clip(e_k − sign(g_k), −1, 1)` for every coordinate with g_k ≠ 0, with no rate, no magnitude, and no memory
  of earlier evidence. Tiles use FP32 masters + Adam; E uses magnitude-free sign steps.
- **Power.** Seed spread is ~1.5 bits at 4–10 B but cells at ≥48 B have SE 0.01–0.03 bits, so a far
  effect ≥ 0.1 bits is detectable with 2 seeds × 60 pairs. The planned runs are underpowered for near-range claims, not for reach.

## Assumption
"Lexame" is the owner's name for the unified model suite that will combine the inference-efficiency
and GPU-efficiency mechanisms. It is out of scope until D1–D4 have a passing arm.
