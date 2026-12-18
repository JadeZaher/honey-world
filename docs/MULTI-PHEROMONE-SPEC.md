# Multi-Pheromone Stigmergic Context Specification

**Date:** 2026-12-17  
**Status:** Design spec (`[implemented]` for dual-channel + activation-shaping `PheromoneBank` prototype; `[planned]` for flower-tagged cue channels & time-series derivatives in full runs).

## 1. Per-Anchor Telemetry & Time-Series Derivations

At every anchor position `t` (and stream `b`), the tiled core already computes rich multi-layer signals with zero extra forward passes:

| Layer | Instantaneous Signal `s_t` | Time-Series Derivatives | Polarity |
|---|---|---|---|
| **Embedding** | Distinctiveness `||ctx_t - mean(ctx)||`, norm `||ctx_t||` | Velocity `Δctx_t = ctx_t - ctx_{t-1}`, cosine novelty `1 - cos(ctx_t, ema_ctx)` | `+` (novel entity) / `-` (common stopword) |
| **Routing** | Confidence margin `r_(1) - r_(2)`, router entropy `H(r_t)` | Route switch rate `1[arg_t != arg_{t-1}]`, tile visit streak | `+` (confident route) / `-` (confused/looping) |
| **Activation** | FFN gate magnitude, pre-activation RMS, knot overflow | RMS drift `ΔRMS_t` | `+` (expressive) / `-` (saturating/overflow) |
| **Prediction / Credit** | Cross-entropy surprisal `CE_t`, predictive entropy `H(p_t)`, StepJEPA latent error | Surprisal spike `CE_t - ema(CE)`, repetition detector | `+` (salient cue) / `-` (predictable loop) |
| **Flower / Shared Memory** | Active flower family tag `f_t`, shared-memory effective record count | Cross-window trail persistence | `+` (flower-scoped cue binding) |

## 2. Pheromone Species (Multi-Channel Bank)

Each anchor may deposit into **multiple pheromone channels** simultaneously, each with its own evaporation half-life `ρ_c` and target effector:

| Channel | Half-life (`ρ`) | Driven By | Target Effector |
|---|---|---|---|
| **`route` (`P_route+`, `P_route-`)** | Medium (`0.10`) | Surprisal + embedding distinctiveness + routing margin | Signed ACO bias on `Core.routes`: `β(ctx · (P+ - wP-)^T) / √D` |
| **`act` (`P_act`)** | Fast (`0.25`) | Embedding novelty + activation RMS | FiLM modulation of `Tile.forward` gated FFN: `silu(w_gate(h) * (1 + g) + s) * w_up(h)` |
| **`pred` (`P_pred`)** | Slow (`0.03`) | High-surprisal entities + StepJEPA latent target | Virtual prefix K/V token in `Tile.forward` + optional readout residual |
| **`alarm` (`P_alarm`)** | Fast (`0.35`) | Low-entropy loops + knot overflow | Repels routing away from looping tiles; damps local update gain |
| **`flower[f]` (`P_flower`)** | Very slow (`0.01`) | Flower-labeled cue episodes (`cue_family = f`) | Dedicated per-flower shared-memory pheromone slot preventing cross-family dilution |

## 3. Shared Memory Pheromone Layer

In `Core` (and in `hexweave`'s shared memory), the pheromone bank lives as a compact, always-resident tensor `[B, C, N_tiles, D]` (~1 MB per channel at 1,017 tiles × `D=256`). Because deposits are detached across windows, memory stays **O(1) bounded** regardless of sequence length, while multi-timescale evaporation (`ρ_fast > ρ_med > ρ_slow`) gives the colony simultaneous short-, medium-, and long-range decentralized context.

## 4. Falsifiable Ablations (Planned)
1. **Activation-shaping (`P_act`) on/off** at identical compute: measure held-out `dev_bpb` and greedy loop rate.
2. **Multi-timescale (`fast + slow`) vs single-timescale (`ρ = 0.10`)**: measure sequential dev continuation `delta_shuf` at 256 B and 512 B gaps.
3. **Flower-tagged cue pheromones (`P_flower`) vs untagged**: measure `cue_effect` and `both_correct` on disjoint-vocabulary mirrored twins (`honey_world.probes`).
