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

## Assumption
"Lexame" is the owner's name for the unified model suite that will combine the inference-efficiency
and GPU-efficiency mechanisms. It is out of scope until D1–D4 have a passing arm.
