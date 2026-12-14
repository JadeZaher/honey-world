---
type: finding
date: 2026-12-14
scope: external research review — INTACT and SADL papers, cross-referenced with hexweave empirical findings
status: approved-by-owner (external research, no code change)
---

# INTACT + SADL: external research review for hexweave ecosystem

## Papers reviewed

1. **INTACT** (arXiv 2607.26056, Sun et al.): Isomorphic Intent-to-Action Learning for Search-Free World Models
2. **SADL** (arXiv 2611.21596, Sun et al.): On the Demand-Supply Geometry of Representation Collapse

Both from Zhejiang University / Tsinghua / RoboParty Lab. INTACT is the control arm; SADL is the anti-collapse arm.

## 1. INTACT: what it solves and how

**Problem.** JEPA world models learn forward dynamics ("given action *a*, what latent change?") but at deployment still need thousands of CEM candidate sequences to find the action producing a desired change. This is a representation–control asymmetry: action shapes the latent during training, but deployment starts from generic proposals.

**Mechanism.** Two intent families share the same predictor graph:
- **Successor intent** `m_t = z_{t+1} - z_t` (physical, attached during training)
- **Goal intent** `m_goal = sg(z_g) - z_t` (deployable, detached — stop-gradient on the goal state)

Both receive a 4-slot grammar: (current state, first-order intent, state–intent interaction, previous-action context). No pointwise loss forces the endpoints to coincide; the isomorphism emerges from shared structure.

**Key results.**
- 95.61% Direct macro SR in 1 epoch, 0 search candidates (PushT/Cube/Reacher/TwoRoom)
- Shared-encoder across 4 tasks: 91.22% Direct macro SR
- Action-family correspondence (CKA = 0.940, kNN overlap = 0.495, R² = 0.863) predicts control success better than task clustering or high effective rank alone
- r = 0.968 between predicted–expert kNN overlap and Direct SR across 15 checkpoints

**The deep insight.** "Intent–action relation, rather than task clustering, tracks control." Higher effective rank or cleaner task clusters do not certify a useful control representation. What matters is whether the latent directions that carry action-relevant distinctions survive the encoding.

## 2. SADL: what it solves and how

**Problem.** In JEPAs, the encoder representation H is dominated by a shared component from initialization (~0.01% sample variation energy). A batch-normalized projector puts this shared direction in its null space, so neither the Demand Regularizer nor the task loss can act on it. The projector can remix existing variation to satisfy endpoint constraints, but cannot recover what H has lost.

**Mechanism.** Three measurement functions:
1. **Excitation** F_exc(H) — normalized log-determinant of sample covariance / uncentered energy, sensitive to both shared-component dominance and spectral concentration
2. **Transmission** F_tr(H, Z) — regularized canonical correlation, measures whether H's variation actually reaches Z
3. **Regularizer readout** F_reg(Z) — how satisfied the Demand Regularizer is

Supply k = min(excitation, transmission). Demand q = √(q_reg · q_exc). One-sided penalty:

**S = [log((q + ε) / (k + ε))]²₊** — zero when supply meets demand.

**Key results.**
- Collapse rate 50% → 0% over 10 seeds
- erank(H) rises 3.4–6.4× after 1 epoch
- Prediction loss drops 20–303×
- Works across 10+ Demand Regularizers (VICReg, SIGReg, QQWorld, Student-t, GMM, Sphere, VIC moments)
- No extra parameters or architectural changes
- Stable over λ_S ∈ [0.01, 1.0] without retuning (adaptive demand removes per-setting tuning)

**Critical mechanism.** The encoder's final LayerNorm *bias* grows to cancel the shared mean — SADL's gradient reaches the shared direction through the bias, bypassing the projector Jacobian's null space.

## 3. Cross-reference with hexweave ecosystem findings

### 3.1 Shared-component collapse ↔ hexweave v2/v3

SADL's shared-component diagnosis maps directly onto hexweave's connected v2 and v3 findings:

| SADL finding | Hexweave analog |
|---|---|
| H dominated by shared component from init (~0.01% energy) | v2: center-tile masters at RMS 32.9, one visit maps RMS-1 → RMS 1.1e5 |
| BN projector null space hides shared direction | v2: RMS-normalized readout hides explosion from loss (held-out 4.09 while corrections = 1.4e-5) |
| E tends to rank one, every prefix row → same vector | v3: E σ₁/σ₂ rose to 9.7, effective rank 6.8, routed state cosine with E's top direction = 0.69 |
| LayerNorm bias grows to cancel shared mean | v4: post-visit RMS normalization (functional analog) |

**What hexweave already has:** v4's post-visit RMS normalization and v5's target-conditioned credit predictor are functional analogs of SADL's supply correction. The credit predictor, conditioned on the target byte's embedding, gave cosine 0.97 and trust 0.82 — it solved the *collapse* problem.

**What hexweave doesn't have:** SADL's measurement infrastructure (excitation, transmission, demand readout) that would diagnose the supply-demand mismatch *before* it manifests as collapse. Hexweave's diagnostics are currently reactive (visit_rms, σ₁/σ₂, trust) rather than predictive.

### 3.2 INTACT intent-to-action ↔ hexweave's credit direction problem

The deepest connection: INTACT shows that learning the inverse mapping (goal → action) alongside the forward mapping (action → outcome) is what makes control search-free. This directly addresses hexweave's core failure mode:

| INTACT concept | Hexweave analog | Status |
|---|---|---|
| Forward dynamics (action → latent change) | Tile forward pass (input → residual + correction) | ✅ implemented |
| Inverse interface (goal intent → action) | Credit predictor (target embedding → local correction) | ⚠️ v5 solved credit *quality* but not credit *use* |
| Intent families share predictor graph | Anchor-exact gradient is the "true" inverse; predicted credit is the "learned" inverse | ⚠️ v5.4 anchor_exact beats predicted credit |
| Action-family correspondence predicts control | Cue-gap probe measures whether the model uses far cues | ❌ all runs show 0.00 ± 0.02 at 48+ B |

**The critical gap:** INTACT's predictor attends back to the prompt KV cache to look up chain rules. Hexweave's credit predictor is a per-tile MLP that maps (local_prefix, target_embedding) → correction. It cannot look up *which* memory record matches the current need. This is exactly honey-world's diagnosed problem: "step_predictor(z) rolls z_t → z_{t+1} without attending back to the prompt KV cache."

### 3.3 The unsolved problem: signal extraction

INTACT and SADL together solve:
1. ✅ Representation collapse (SADL)
2. ✅ Dynamics prediction (JEPA + SADL)
3. ✅ Control synthesis (INTACT)

Hexweave's evidence reveals a fourth problem they do not address:

4. ❌ **Gradient dilution** — When the task signal is overwhelmingly local (200:1 dilution on natural text), neither preventing collapse nor learning forward dynamics nor synthesizing control ensures that the *relevant* distinctions survive. v5's excellent credit (cosine 0.97, trust 0.82) still produced worse held-out than frozen tiles because continued tile learning overdrove the center.

**Hexweave's quantitative evidence for this:**
- 98% of byte CE gradient goes to locally predictable spelling/grammar
- <0.5% goes to entity-binding transitions
- 1.05M anchors drove bpb from 2.26 → 1.67 but mirrored families stayed at chance (30/60)
- All cue-gap effects at 48+ B are 0.00 ± 0.02 across every architecture variant tried

### 3.4 Memory reach (B1) is the binding constraint

SADL's transmission function measures whether H's variation reaches Z. Hexweave's B1 bound shows the memory literally cannot carry a cue past 2 positions (FIFO of 32 records × 19 records/position = 2 positions). No amount of representation learning can produce far-cue lookup when the physical channel cannot hold the signal.

**Implication:** Before any architectural improvement inspired by INTACT or SADL can show far-range effects, the memory reach must be fixed. The planted-task arm (DIAGNOSTICS.md arm 2) is the correct experiment: it tests whether the architecture can use a far cue when the task *forces* it, under controlled conditions.

## 4. Concrete implications for next steps

| Priority | Action | INTACT/SADL basis |
|---|---|---|
| 1 | Probe the four planted runs (running now) | Arm 2 of DIAGNOSTICS.md: tests whether credit is the bottleneck (INTACT's inverse mapping insight) |
| 2 | Fix memory reach B1 (reduce write rate or increase capacity) | SADL's transmission function: "supply reaches demand" requires a physical channel |
| 3 | Add SADL-style measurement to hexweave (F_exc, F_tr per tile) | Early diagnosis of the v2/v3 collapse mode instead of reactive metrics |
| 4 | Implement latent-conditioned decoding in honey-world (z_k → byte head attention over prompt KV) | INTACT: predictor must attend back to prompt to look up chain rules |
| 5 | Explore demand-supply matching targeted at *cue-carrying* directions, not total spectral rank | SADL equalizes all directions; hexweave needs the 0.5% that carry bindings amplified, not the 98% |
| 6 | Consider intent-to-action for the embedding update (D5 option B) | INTACT's isomorphism: the update rule should learn the inverse of "which byte produced this gradient" |

## 5. Open question: optimal latent geometry

INTACT's correspondence results and hexweave's gradient dilution evidence converge on the same answer: the optimal latent geometry for prediction and control is **not isotropic**. It is one where:

1. The directions carrying action-relevant distinctions (entity bindings, causal transitions, cue-target mappings) are preserved and amplified, even though they carry a tiny fraction of total prediction variance
2. High effective rank is necessary but not sufficient — SADL's spectral equalization is a floor, not a ceiling
3. What matters is the *structure* of the representation (which directions correspond to which distinctions), not its *shape* (isotropic vs anisotropic)

This is closer to INTACT's action-family correspondence than to SADL's spectral equalization. The practical implication: measuring erank(H) or mean cosine is necessary but not sufficient. The cue-gap probe and mirrored-twin evaluation measure exactly the right thing — whether the distinctions that matter for control survive — and they consistently show the architecture fails at them.
