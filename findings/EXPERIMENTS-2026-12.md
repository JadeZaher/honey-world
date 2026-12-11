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
| `honey-mix20-cue-393k-20261210` | `hexweave-gpu` (21.86% mix, 4×) | 393,216 | *running* | *running* | *pending* | *pending (+ non-greedy nucleus completions)* | IN_PROGRESS |

## 3. `honey-world` StepJEPA Benchmark Matrix (RTX 4060, 400 steps)

| Arm | Final `ans` / `jepa` | ID (`h=2`) Acc / Both / Cue Eff / `\|blind\|` | OOD (`h=3`) Acc / Both / Cue Eff / `\|blind\|` | Mean Halt (ID / OOD) |
|---|---:|---|---|---:|
| `stepjepa` (`w=0.5`) | `0.0016 / 0.0365` | `25.8%` / `4/64` / `-2.413±0.498` / **`2.945`** | `23.4%` / **`3/64`** / `-4.670±0.493` / `3.131` | `1.80/2` / `2.27/3` |
| `stepjepa-shuf` (`w=0.5`) | `0.0000 / 0.2142` | `43.0%` / `10/64` / `-2.343±0.738` / `3.642` | `14.8%` / `0/64` / `-5.013±0.345` / `2.996` | `1.95/2` / `2.55/3` |
| `baseline-no-jepa` (`w=0.0`) | `0.0000 / 0.0000` | `37.5%` / `10/64` / `-4.681±1.285` / `6.725` | `25.8%` / `2/64` / `-6.236±0.950` / `7.740` | `1.31/2` / `1.54/3` |

**Diagnosis:** Fixed 8-class training chains allowed lexical memorization (`ans_loss → 0.0000`). Next `honey-world` iteration should use **procedural random-token variable chains** (unbounded symbol vocabulary per batch) so the only way to minimize `ans_loss` + `jepa_loss` is genuine abstract variable binding.
