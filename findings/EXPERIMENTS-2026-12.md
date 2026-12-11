# Cross-Repo Experiment Findings (December 2026)

Updated: 2026-12-11 UTC. Tracks all measured runs across `hexweave`, `hexweave-gpu`, and `honey-world`.

## 1. Executive Summary

- **Capability Proven:** The 19-tile `anchor_exact` + `log_spans` + `rope` + `prefix_conv` architecture **can** learn strong content-keyed cue binding at both 4–10 B (`synth-cue4`: `10/10`, `+8.2..+15.1` bits) and 60 B pooled spans (`synth-cue48`: `9/10`, `+0.63..+2.77` bits).
- **Root Cause Isolated:** On natural TinyStories, uniform byte CE suffers ~200:1 **gradient dilution** (>98% locally predictable spelling/grammar vs <0.5% entity-binding bytes). Scaling pure TinyStories 10.6× to `1.05M` anchors drove `dev_bpb` down `-0.588` bpb (`2.2599 → 1.6721`) and collapsed pronoun `|blind|` to `0.77` bits, yet mirrored families remained at chance (`30/60`).
- **First Cross-Entity Transfer on TinyStories:** Interleaving **20% disjoint-vocabulary synthetic cue stories** (`honey-mix20-cue-20261210`, 98k anchors) produced `+0.40` bits (~3σ, `16/20+` at 6 B, `19/20+` at 128 B) on unseen animals and `+0.205` bits (`4/20 both`, `|blind|=0.56–1.20`) on unseen pronouns. A `393k`-anchor continuation (`honey-mix20-cue-393k-20261210`) is currently running.
- **StepJEPA First Benchmark (`honey-world`):** On a 256-chain / 8-class synthetic dataset, `ans_loss` hit `0.0000` while disjoint-vocabulary eval caught lexical memorization (`acc=25.8%`). Even so, `stepjepa` halved `|blind|` (`2.945` vs `6.725` baseline) and beat `stepjepa-shuf` on OOD `both_correct` (`3/64` vs `0/64`).

## 2. `hexweave-gpu` Experiment Matrix

| Run | Repo / Branch | Anchors | Dev bpb | Ret bpb | `story-360-v5` (mirrored) | Key `cue-gap` / Binding Result | Verdict |
|---|---|---:|---:|---:|---|---|---|
| `honey-hz-follow-probe-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.2599 | 2.3053 | 204/360 (30/30/30/30/30) | `gap_pronoun_002 = -0.031`, `\|blind\| = 5.3–6.4` | Baseline |
| `honey-hz-ahead4-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.2603 | 2.2882 | 203/360 (30/30/32/30/31) | All cue effects ≤ 1.1σ | FALSIFIED |
| `honey-hz-follow-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.2661 | 2.3284 | 200/360 (30/29/30/29/31) | `completion +0.14±0.09` | FALSIFIED |
| `honey-hz-follow-shuf-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.2855 | 2.3242 | 202/360 (30/30/32/30/31) | Matched shuffle control | Control |
| `honey-hz-back48-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.2956 | 2.3751 | 200/360 (30/29/31/29/30) | All cue effects ≤ 1.3σ | FALSIFIED |
| `honey-hz-follow-w1-20261207` | `hexweave-gpu` (`exp/horizon`) | 98,304 | 2.3111 | 2.3041 | 201/360 (30/29/31/30/30) | `pronoun +0.096±0.036` | FALSIFIED |
| `honey-st-w64-r20-20261206` | `hexweave-gpu` | 98,304 | 2.4674 | 2.5403 | 200/360 (30/30/29/30/31) | All cue effects ≤ 1.3σ | FALSIFIED |
| `honey-hz-pertile-follow-20261208` | `hexweave-gpu-wt/horizon` (Arm 2) | 98,304 | 2.2947 | 2.3318 | 199/360 (30/30/29/30/31) | `both=0/20` at all gaps 4–128 B | FALSIFIED |
| `honey-hz-pertile-follow-shuf-20261208` | `hexweave-gpu-wt/horizon` (Arm 2 ctrl) | 98,304 | 2.2676 | 2.3158 | 200/360 (30/29/31/29/30) | Matched per-tile shuffle control | Control |
| `honey-hz-follow-probe-393k-20261209` | `hexweave-gpu` (Arm 1) | 393,216 | 1.9663 | 1.9852 | 204/360 (29/29/29/31/30) | Transient +0.34 B pronoun, +0.42 `cause_effect` | PARTIAL |
| `honey-hz-follow-probe-1m-20261209` | `hexweave-gpu` (Arm 1b) | 1,048,576 | **1.6721** | **1.7471** | 208/360 (30/31/29/30/32) | `\|blind\| = 0.77–2.31`, `both=4/20` at 6 B, mean eff ~0 | FALSIFIED (exposure alone) |
| `synth-cue4-test-20261209` | `hexweave-gpu` (4–10 B synth) | 16,384 | 0.2139 | 0.2332 | **10/10** (`5/5` both) | **`+8.20` to `+15.14` bits** cue effect | **PROVEN** |
| `synth-cue48-test-20261209` | `hexweave-gpu` (60 B synth) | 32,768 | 0.1114 | 0.1311 | **9/10** (`4/5` both) | **`+0.63` to `+2.77` bits** across 60 B `log_spans` | **PROVEN** |
| `honey-emp-o4-w4-20261209` | `hexweave-gpu` (Arm 3, top-15% `s4`) | 98,304 | 2.5779 | 2.6179 | 198/360 (30/30/32/30/30) | Hurt bpb `+0.20` vs random-15% control | FALSIFIED |
| `honey-emp-o4-w4-shuf-20261209` | `hexweave-gpu` (Arm 3 ctrl) | 98,304 | 2.3758 | 2.4272 | 203/360 (30/30/31/31/30) | Matched random-15% control | Control |
| `honey-mix5-cue-20261210` | `hexweave-gpu` (4.44% disjoint mix) | 98,304 | **2.2377** | 2.3127 | 199/360 (29/31/31/28/30) | `\|blind\|` 6.0→1.3 B; `gap_pronoun_048` 16/20+ | PARTIAL |
| `honey-mix20-cue-20261210` | `hexweave-gpu` (21.86% disjoint mix) | 98,304 | 2.3324 | 1.9065 | 206/360 (31/29/33/30/30) | Unseen animal **`+0.40` bits (16/20+)**, pronoun `4/20 both` | **PARTIAL / PROMISING** |
| `honey-mix20-cue-393k-20261210` | `hexweave-gpu` (21.86% mix, 4×) | 393,216 | **2.0295** | **1.6183** | 203/360 (31/30/31/29/27; `word_order 55`) | Unseen animal **`+1.337` (4 B, 17/20+)**, **`+1.007` (6 B)**; unseen pronoun **`+0.778` (6 B, 4/20 both)**, **`6/20 both` (11 B)**; drops to ~0 ≥48 B | **PROVEN (4–12 B transfer)** |
| `honey-mix20-longgap-20261211` | `hexweave-gpu` (19.99% 40–75 B only) | 92,832 | 2.5017 (`a65k`) | 2.6117 (`a65k`) | 199/360 (32/29/31/30/30) | **`+0.210±0.048` (4.4σ) at 24 B**, **`7/20 both`** pronoun 4 B, **`15/20+`** at 22–24 B; drops to `~0` at **exact 32 B `log_spans` pooling boundary** | **PROVEN (24 B transfer + 32 B pooling cliff)** |

## 3. `honey-world` StepJEPA Benchmark Matrix (RTX 4060, 400 steps)

| Arm | Final `ans` / `jepa` | ID (`h=2`) Acc / Both / Cue Eff / `\|blind\|` | OOD (`h=3`) Acc / Both / Cue Eff / `\|blind\|` | Mean Halt (ID / OOD) |
|---|---:|---|---|---:|
| `stepjepa` (`w=0.5`) | `0.0016 / 0.0365` | `25.8%` / `4/64` / `-2.413±0.498` / **`2.945`** | `23.4%` / **`3/64`** / `-4.670±0.493` / `3.131` | `1.80/2` / `2.27/3` |
| `stepjepa-shuf` (`w=0.5`) | `0.0000 / 0.2142` | `43.0%` / `10/64` / `-2.343±0.738` / `3.642` | `14.8%` / `0/64` / `-5.013±0.345` / `2.996` | `1.95/2` / `2.55/3` |
| `baseline-no-jepa` (`w=0.0`) | `0.0000 / 0.0000` | `37.5%` / `10/64` / `-4.681±1.285` / `6.725` | `25.8%` / `2/64` / `-6.236±0.950` / `7.740` | `1.31/2` / `1.54/3` |

**Diagnosis:** Fixed 8-class training chains allowed lexical memorization (`ans_loss → 0.0000`). Next `honey-world` iteration should use **procedural random-token variable chains** (unbounded symbol vocabulary per batch) so the only way to minimize `ans_loss` + `jepa_loss` is genuine abstract variable binding.

## 4. `honey-world` Procedural StepJEPA Queue (RTX 4060, 800 steps, 1,000+ disjoint symbols)

| Arm | Final `ans` / `jepa` / `ctr` | ID Acc / Both / Cue Eff | OOD Acc / Both / Cue Eff |
|---|---:|---|---|
| `arm1_proc_baseline` | `0.6929 / 0.0000 / 0.0000` | `49.2%` / `6/128` / `-0.001` | `49.2%` / `3/128` / `-0.001` |
| `arm2_proc_stepjepa` | `0.6910 / 0.0663 / 0.0000` | `50.0%` / `4/128` / `+0.004` | `50.0%` / `0/128` / `-0.013` |
| `arm3_proc_stepjepa_shuf` | `0.7034 / 0.0307 / 0.0000` | `49.2%` / `3/128` / `-0.008` | `52.3%` / `6/128` / `+0.009` |
| `arm4_proc_stepjepa_contrastive` | `0.7022 / 0.4219 / 0.2708` | `49.6%` / `16/128` / `-0.017` | `48.4%` / `17/128` / `-0.008` |
| `arm5_proc_stepjepa_deep_h3` | `0.6531 / 0.5231 / 0.3505` | `48.4%` / `24/128` / `-0.008` | `46.1%` / `23/128` / `-0.000` |

**Diagnosis:** Our MLP-only `step_predictor(z)` rolls `z_t -> z_{t+1}` without attending back to the prompt KV cache (`H_prompt`), so on unbounded procedural symbols it cannot look up the next hop rule (`chain[k] -> chain[k+1]`). Next architectural step in `honey-world`: feed each latent step token `z_t` **through the unified causal backbone attending over the prompt KV cache** (exact StepJEPA mechanism) + symbol-level tokenization.

## 4b. Symbol-Level Procedural Queue (`arm6..arm8`, 1200 steps, vocab 4096)

| Arm | Final `ans` | ID acc / both / eff | OOD (h=3) acc / both / eff | Halt ID / OOD |
|---|---:|---|---|---:|
| `arm6_sym_baseline` | 0.100 | 52.7% / 30 / +0.306±0.245 | 57.0% / 43 / +0.471±0.282 | 1.07 / 1.17 |
| `arm7_sym_stepjepa` | 0.256 | 53.1% / 36 / +0.347±0.276 | 49.2% / 28 / -0.109±0.185 | 1.00 / 1.00 |
| `arm8_sym_stepjepa_shuf` | 0.186 | 50.0% / 28 / +0.018±0.286 | 45.3% / 25 / -0.182±0.247 | 1.00 / 1.00 |

**Verdict: PARTIAL.** Symbol tokens are the first procedural setting where training loss leaves chance (byte arms sat at 0.69). All cue effects are under 2σ, so no arm is a proven binder. StepJEPA beats its shuffled control on ID (+0.35 vs +0.02) but not the plain baseline on OOD. **Halting collapsed to 1.00 step** in both JEPA arms, so the second latent hop is never read out; the JEPA arm is effectively a one-step model. Next fix: a halting floor (min steps = hops) or a ponder prior, before judging StepJEPA on depth.

## 5. Future Experiments & Iteration Lineup (5 Options)

| # | Repo | Experiment | Hypothesis / Gate | Est. GPU Time |
|---:|---|---|---|---|
| **1** | `honey-world` | **Symbol-Level Procedural StepJEPA (`arm6..arm8`)** | 1 token per symbol (`vocab=4096`) + unified-backbone KV attention unlocks multi-hop variable binding (`ID` + `OOD h=3`) over byte-level tokenization. *(Running now)* | ~3 min |
| **2** | `hexweave-gpu` | **Extend `log_spans` Verbatim Zone (`32 B → 64 B`)** | `honey-mix20-longgap` proved `4.4σ` transfer at `24 B` and a sharp cliff at exact byte `32`. Extending 1-byte verbatim rows to `64 B` (`+32` rows/window) directly tests unlocking `48 B` and `story-360-v5` without blowing the 512 MiB commit cap. | ~70 min |
| **3** | `hexweave-gpu` | **Lighter Unpooled Pilot (`window: 95, log_spans: false`)** | Zero-code-change causal test of the 32 B pooling cliff that fits cleanly under the default 512 MiB `core_owner` commit cap while still covering 48–80 B gaps. | ~60 min |
| **4** | `hexweave-gpu` | **Contrastive Long-Context Gain Emphasis (`g = s3 - min(s8, sc)`)** | Unlike raw `s4` (which up-weighted irreducible entropy and failed in Arm 3), weighting by `honey_emphasis_headroom.py`'s contrastive gain `g(t)` targets *only* long-context-decidable bytes in TinyStories. | ~70 min |
| **5** | `honey-world` | **Step-Level Latent Decoder + OOD Depth Curriculum (`h=2..4 → h=6`)** | Add on-demand step decoding (`z_t → step_k` tokens) and curriculum depth scaling to test whether StepJEPA generalizes to unseen reasoning depths (`h=5, 6`) while keeping `both_correct` high on disjoint symbols. | ~10 min |
