# Planned Autoresearch Arms — Rev 2 (Post-8-Agent Dual Adversarial/Advocate Review)

**Date:** 2026-12-17  
**Status:** `[planned, dual-reviewed]` — All 4 arms underwent independent Adversarial + Advocate review (`workflow task-330`, 8 agents) and incorporate every consensus numerical, causality, and memory-cap fix below.  
**Memory & Harness Contract:** Execute under `python -m honey_world.bounded` (`<= 3,584 MiB` commit cap, `<= 4` CPU threads), compare against compute/parameter-matched controls, log inline verbatim inference samples in `findings/INFERENCE-LOG.md`, and report `dev_bpb`, `eff_rank`, and cross-seed Plato's Key Procrustes transfer (`R = UV^T, alpha`).

---

## Arm P1 (Rev 2): Disjoint Two-Wave Stigmergic Composition (`--waves 2`)

### Dual-Review Fixes Incorporated
- **Disjoint Wave Tile Banks (fixes in-place `adam_step`/`deposit` corruption & double-stepping):** Partition `N_tiles` into disjoint banks (`[0 .. N/2 - 1]` for Wave 1, `[N/2 .. N - 1]` for Wave 2, e.g. `N = 16`, `visits = 4` per wave) by slicing `Core.router` and `PheromoneField` (`+0` router params). Wave-2 backward and Wave-1 backward touch strictly disjoint tiles, keeping `resident = 2` bit-exact.
- **Pre-Attention `RMSNorm` & Pure Pre-LN Trunk (fixes 2,500x QK scale jump & skip-adjoint bug):** Add pre-attention `RMSNorm` inside `Tile.forward` on a clean additive residual trunk:
  `u_1 = ctx + 0.5 * delta_1(ctx)`, `h_2 = u_1 + 0.5 * delta_2(u_1)`, `logits = core.logits(h_2)`.
  Exact adjoint: `g_h2 = dLoss/dh_2`; Wave-2 backward updates Wave-2 tiles and accumulates `g_u1 = g_h2 + 0.5 * sum_{k in W2} (d delta_{2,k}/d u_1)^T g_h2`; Wave-1 backward updates Wave-1 tiles and `core.emb` from `0.5 * g_u1`. Wire identical 2-wave forward in `predict()`.
- **Unconfounded Controls (`N = 16`):**
  - **C1a (Equal-FLOP 1-wave):** `N = 16`, 1-wave, `visits = 4` with `0.5` residual scale at equal total tile-evaluations.
  - **C1b (Equal-Visits/Step 1-wave):** `N = 16`, 1-wave, `visits = 8` (50% sparsity, avoiding dense `8/8` router collapse) with `0.5` residual scale at `1,500` steps.

### Pre-Registered Falsifiers
- **Win:** Beats both C1a and C1b by `>= 0.03 bpb` on `dev_bpb` and achieves `> 2 sigma` `cue_effect` at `48-128 B` on flower cue-gap twins.
- **Falsifier:** Matches or trails C1b (`N=16, visits=8` flat).

---

## Arm P2 (Rev 2): Contextual Delta-Rule Fast-Weight Matrix Pheromones (`S in R^{B x N_tiles x 32 x 32}`)

### Dual-Review Fixes Incorporated
- **Contextualized Keys/Queries (fixes single-byte ASCII aliasing):** Derive `k_i = normalize(w_pk(attended_i))` and `q_i = normalize(w_pq(attended_i))` from contextualized multi-head ALiBi `attended_i` (not raw byte embedding `x_i`), with bounded `v_i = tanh(w_pv(out_i))` and per-token sigmoid write gate `beta_i = sigmoid(w_beta(attended_i))` (replacing window-wide `softmax` dilution).
- **Mandated 1-Step Differentiable Deposit + Phase-B Readout Adjoint (fixes dead `@torch.no_grad()` `w_pk, w_pv` & `sum_tiles` `w_pq, w_po`):** Accumulate `(w_pq, w_po)` gradients during Phase-B tile recomputation; stage detached `(attended_i.detach(), out_i.detach())` and execute out-of-place 1-step differentiable Delta updates *after* `Core` `adam_step` (`< 45 MiB` graph, `0` extra resident tiles).
- **Chunk-Pooled Signed Routing Affinity (fixes `2.03 GiB` `[B, T, K, r]` tensor blowup at 1B):** Pool `q` over causal windows/chunks before querying `S`, mean-center across tiles (`aff - aff.mean(-1, keepdim=True)`) so `S = 0` tiles aren't starved, and retain `neg_field` repulsion.
- **Control C2:** Vector dual-channel pheromone + matched `32k`-param `Core` bottleneck evaluated on sequential multi-window dev continuations (`w1 -> w2`).

### Pre-Registered Falsifiers
- **Win:** Sequential dev continuation `bpb_warm - bpb_shuf <= -0.0045 bpb` (`>= 5x` over `-0.00084 bpb`) and `both_correct` above chance on multi-pair twin probes.
- **Falsifier:** `bpb_warm - bpb_shuf` within `0.001 bpb` of C2 or spectral norm `||S||_2` instability.

---

## Arm P3 (Rev 2): 1-Step Differentiable Cross-Window Write Gate + Multi-Timescale `PheromoneBank`

### Dual-Review Fixes Incorporated
- **Gate *After* Normalization + Decay Scaling (fixes `F.normalize(g_c * z)` gate cancellation & `33x` slow-channel explosion):** Use zero-initialized residual write `u = F.normalize(out + write_proj(out))` multiplied *after* normalization by `scale * rho_c * g_c`, bounding every channel's steady-state norm to `<= scale` regardless of `rho_c in {0.01 .. 0.35}` and keeping C3 (`0`-step detached) basis-aligned at step 0.
- **Differentiable Top-k Routing Weights + Vector `act` FiLM (fixes dead `route`/`alarm` gradients & rank-1 `ap.mean`):** Weight visited tile outputs by `visits * softmax(r_topk)` (identically in P3 and C3 so `Loss_t` differentiates through `route`/`alarm` affinity!) and replace scalar `ap.mean(-1)` with per-channel `0.5 * tanh(ap)`.
- **Post-`adam_step` Out-of-Place Global Detach + Boundary Resets (fixes autograd version-counter crash & unvisited-tile graph leak):** Globally `.detach()` *all* channels/tiles from `t - 2`, run `Core` `adam_step`, then functionally assign new `P_c` tensors from buffered `out.detach()`. Stash/zero `P_c` during `dev_bits` and reset streams crossing `DOC_END = 3`.

### Pre-Registered Falsifiers
- **Win:** Non-zero `write_proj`/`write_gate` gradients on all 4 channels, `P3` beats detached `C3` on sequential `bpb_warm - bpb_shuf` by `>= 0.003 bpb`.
- **Falsifier:** Indistinguishable from detached `C3` (indicating 1-window 256-B credit is too short without multi-step StepJEPA critic targets).

---

## Arm P4 (Rev 2): Causal Lookback Chunk Routing + Host-RAM L2 Page Cache (1B Scale Efficiency)

### Dual-Review Fixes Incorporated
- **Strictly Causal Lookback Chunk Routing (fixes future-byte teacher-forcing leak & ragged `greedy` mismatch):** Chunk `c = pos // 32` routes strictly from the *previous completed chunk* `[32(c-1) : 32c]` (and byte `0` embedding for `c = 0`), with per-sequence top-`m` (`m = 4`) or microbatch-dwelled active set `M = 16` and uncapped sequence-invariant `predict()` at evaluation. Zero future tokens ever enter position `t`'s route.
- **Safe Host-RAM L2 Budget & Mixed-Precision Master Rule (fixes `3.5 GiB` commit breach & `bf16` weight underflow):** Store `32`–`48` unpinned L2 CPU tiles with **`fp32` master weights** (`adam_step` requires `fp32` so `lr * wd = 1e-5` does not underflow `bf16` near `1.0`) and `bf16` optimizer moments (`~240–360 MiB`, keeping 1B job commit `< 2.85 GiB` vs `3,584 MiB` cap). Replace `1,017` `.nonzero()` GPU syncs in `step.py` with `torch.bincount`, and call `store.flush()` in `save()`/`close()`.
- **Clean 2x2 Ablation (`K = 1,017`, 30 steps + `K = 256` sparsity-matched quality check):** Separate `(Per-Byte vs Causal-Chunk Routing) x (Disk-Only vs Host-RAM L2)` on the identical `4H-ALiBi` binary.

### Pre-Registered Falsifiers
- **Win:** `>= 8x` reduction in `pages_written` and `s/step <= 2.5 s` at `K = 1,017` inside `< 3.0 GiB` commit, with `<= 0.02 bpb` quality delta at matched `M/K` sparsity.
- **Falsifier:** Router monopoly (`< 20%` tile coverage over 500 steps) or `> 0.05 bpb` quality loss vs per-byte routing.
