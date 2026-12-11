# Honey World Architecture

## 1. Problem Statement (From Hexweave → StepJEPA)

In Hexweave (`hexweave-gpu`, Dec 2026), we established two hard empirical facts:
- **Capability:** A small causal routed architecture learns `+8..+15` bits of 4 B cue binding (`10/10`) and `+0.6..+2.8` bits of 60 B cue binding (`9/10`) when cue-dependent transitions make up a meaningful share of the gradient.
- **Gradient dilution:** On natural stories (TinyStories), uniform token CE spends >98% of its gradient on local syntax/spelling. Even after `1.05M` anchors (`1.6721` dev bpb), mirrored-pair accuracy stayed at `30/60` chance.

**StepJEPA** ([arXiv:2611.40377](https://arxiv.org/html/2611.40377v1)) addresses this structurally by moving reasoning from surface tokens to **step-level latent states**:

```mermaid
flowchart LR
    X["Prompt Tokens (x)"] --> E["Unified Causal Backbone"]
    E --> Z0["Initial Latent State z_0"]
    Z0 --> P["JEPA Latent Step Predictor (z_t -> z_{t+1})"]
    P --> H{"Adaptive Halting Gate h(z_t)"}
    H -- "continue (t < T_max)" --> P
    H -- "halt" --> R["Answer / Step Decoder Head"]
    Y["Target Step Tokens (y_{t+1})"] --> EMA["EMA Target Encoder (stop-grad)"]
    EMA --> ZT["Target Latent z*_{t+1}"]
    P -. "JEPA Cosine/MSE + Contrastive Twin Loss" .-> ZT
```

## 2. Core Components

1. **Unified Single Backbone (`StepJEPAModel`):**
   - One causal Transformer (RMSNorm, RoPE, SwiGLU) serves as both the token encoder/decoder and the latent step processor.
   - `<1%` extra parameters: a lightweight `step_proj` (latent transition), `halt_head` (scalar halting probability `p_t = sigmoid(w^T z_t + b)`), and `ema_encoder` (exponential moving average of the backbone weights, stop-gradient).
2. **Step-Level JEPA Transition Loss (Anti-Collapse):**
   - For a multi-step reasoning chain `(x, step_1, ..., step_K, answer)`:
     - Target latents `z*_k = sg(EMA(step_k))` are unit-normalized.
     - Predicted latents `z_hat_k` roll forward from `z_0 = Backbone(x)` via `z_hat_{k} = Predictor(z_hat_{k-1})`.
     - **Transition loss:** `L_jepa = 1 - cos(z_hat_k, z*_k)` + **batch variance floor** (prevents constant-vector collapse).
     - **Answer readout loss:** `L_ans = CE(Readout(z_final), answer)`.
     - **Adaptive halting loss:** PonderNet / geometric halting penalty encouraging early exit once `z_t` stabilizes, while allowing OOD depth generalization (`T_eval > T_train`).
3. **Mirrored-Twin Probe Discipline (`probes.py`):**
   - Train and eval use **strictly disjoint entity/attribute vocabularies**.
   - Every eval item has a **mirrored twin** (swapping the entity/premise flips the true conclusion).
   - We report:
     - `cue_effect = (margin_A + margin_B) / 2` (in bits; `0` = blind to premise, `>0` = genuine binding)
     - `|blind| = |margin_A - margin_B| / 2` (prior skew)
     - `both_correct` (fraction of twin pairs where *both* A and B are answered correctly)
     - `mean_halt_steps` (adaptive compute depth)
