# Cross-Repo Experiment Findings (December 2026)

Updated: 2026-12-14 UTC. Tracks all measured runs across `hexweave`, `hexweave-gpu`, and `honey-world`.

## 1. Executive Summary

> **Audit 2026-12-11 (independent review).** Verdicts below were downgraded where the evidence does not support them. Rules now in force: compare against the matched-exposure plain-TinyStories checkpoint (not the 98k one); one seed and 20 pairs per gap cell means ±0.3 bits is within noise at 4–12 B; `story-360-v5` mirrored families are the target metric and **no run has moved them off chance (28–33/60)**; ret bpb on mixture corpora includes synthetic text and is not comparable across arms.

- **Recall capability (not generalisation):** The 19-tile architecture can memorise content-keyed cue→word maps at 4–10 B (`synth-cue4`) and across 60 B pooled spans (`synth-cue48`). Both `heldout.txt` files reuse the training sentences, so these rule out a broken backward pass; they do not show transfer.
- **Root Cause Isolated:** On natural TinyStories, uniform byte CE suffers ~200:1 **gradient dilution** (>98% locally predictable spelling/grammar vs <0.5% entity-binding bytes). Scaling pure TinyStories 10.6× to `1.05M` anchors drove `dev_bpb` down `-0.588` bpb (`2.2599 → 1.6721`) and collapsed pronoun `|blind|` to `0.77` bits, yet mirrored families remained at chance (`30/60`).
- **Cross-entity transfer lead (animals only, one seed):** At matched 393k exposure, the 20% mixture vs plain TinyStories gives unseen-animal cue effect `+1.34±0.39` vs `+0.24±0.21` (4 B) and `+1.01±0.29` vs `−0.06±0.18` (6 B), about 2.5–3σ. Pronouns: `+0.47±0.20` vs `+0.34±0.16` at 4 B (no difference), `+0.78±0.33` vs `+0.10±0.12` at 6 B (~2σ). Plain TinyStories' own 393k positives reversed at 1M, so short-gap cells swing by ~±0.3 bits between checkpoints. **Seed 11 fails to replicate** (4 B +1.34→+0.47, 6 B +1.01→−0.57); the mix20 lead is an **exposure effect** (unpaired control matches or beats paired at every gap).
- **Planted runs (decisive arm):** Paired shows +0.01 to +0.05 bits at 8-48B vs ~0 for unpaired, but within SE. Both_right ≤ 2/60. No far-gap binding. Flower/K arms: K=4 s7 near-range signal not replicated on s11. No run produces binding at ≥48B.
- **honey-world arms 12-17 + text runs:** All at chance across both seeds. StepJEPA halting collapsed to ~1 step. LM head text runs: dev_bpb 2.08-2.10; no StepJEPA vs baseline difference; no far-gap binding.
- **StepJEPA First Benchmark (`honey-world`):** On a 256-chain / 8-class synthetic dataset, `ans_loss` hit `0.0000` while disjoint-vocabulary eval caught lexical memorization (`acc=25.8%`). Even so, `stepjepa` halved `|blind|` (`2.945` vs `6.725` baseline) and beat `stepjepa-shuf` on OOD `both_correct` (`3/64` vs `0/64`).
**Correction 2026-12-14 (later session):** the StepJEPA First Benchmark bullet above was deleted by a bad edit on 2026-12-14 and is restored verbatim.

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
| `synth-cue4-test-20261209` | `hexweave-gpu` (4–10 B synth) | 16,384 | 0.2139 | 0.2332 | **10/10** (`5/5` both) | **`+8.20` to `+15.14` bits** cue effect (heldout = train sentences) | RECALL ONLY |
| `synth-cue48-test-20261209` | `hexweave-gpu` (60 B synth) | 32,768 | 0.1114 | 0.1311 | **9/10** (`4/5` both) | **`+0.63` to `+2.77` bits** across 60 B `log_spans` (templates seen in training) | RECALL ONLY |
| `honey-emp-o4-w4-20261209` | `hexweave-gpu` (Arm 3, top-15% `s4`) | 98,304 | 2.5779 | 2.6179 | 198/360 (30/30/32/30/30) | Hurt bpb `+0.20` vs random-15% control | FALSIFIED |
| `honey-emp-o4-w4-shuf-20261209` | `hexweave-gpu` (Arm 3 ctrl) | 98,304 | 2.3758 | 2.4272 | 203/360 (30/30/31/31/30) | Matched random-15% control | Control |
| `honey-mix5-cue-20261210` | `hexweave-gpu` (4.44% disjoint mix) | 98,304 | **2.2377** | 2.3127 | 199/360 (29/31/31/28/30) | `\|blind\|` 6.0→1.3 B; `gap_pronoun_048` 16/20+ | PARTIAL |
| `honey-mix20-cue-20261210` | `hexweave-gpu` (21.86% disjoint mix) | 98,304 | 2.3324 | 1.9065 | 206/360 (31/29/33/30/30) | Unseen animal **`+0.40` bits (16/20+)**, pronoun `4/20 both` | **PARTIAL / PROMISING** |
| `honey-mix20-cue-393k-20261210` | `hexweave-gpu` (21.86% mix, 4×) | 393,216 | **2.0295** | **1.6183** | 203/360 (31/30/31/29/27; `word_order 55`) | Unseen animal **`+1.337` (4 B, 17/20+)**, **`+1.007` (6 B)**; unseen pronoun **`+0.778` (6 B, 4/20 both)**, **`6/20 both` (11 B)**; drops to ~0 ≥32 B. Vs plain 393k: animal 4–6 B ~2.5–3σ better; pronoun 4 B no better | PARTIAL → **pairing NOT the cause** (see unpaired row) |
| `honey-mix20-unpaired-393k-20261212` | `hexweave-gpu` (21.86% mix, cue/target shuffled, seed 7) | 393,216 | — | — | 206/360 | Animal **`+0.92±0.33` (4 B)**, `+0.86±0.29` (6 B), `+0.79±0.22` (10 B), `+0.36±0.09` (24 B), `+0.09` (32 B), ~0 ≥48 B; pronoun `+0.95±0.26` (6 B). Matches or beats the paired mix at every gap | **CONTROL: mix20 lead is an exposure effect**, not cue→target pairing; probes in `hexweave-gpu/work/probes/*unpaired-393k*` |
| `honey-mix20-cue-393k-s2-20261212` | `hexweave-gpu` (paired mix, **seed 11**) | 393,216 | — | — | 204/360 | Animal `+0.47±0.19` (4 B), **`−0.57±0.31` (6 B)**, **`−0.44±0.24` (10 B)**, `+0.08` (24 B), `+0.18±0.05` (48 B, 15/20; 1 of 16 cells, treat as noise until replicated); pronoun all within ±0.21 | **SEED FAILS TO REPLICATE** seed-7 near-range lead (4 B +1.34→+0.47, 6 B +1.01→−0.57). Seed spread ≈ 1 bit at 4–10 B, larger than any between-arm difference so far |
| `honey-mix20-longgap-20261211` | `hexweave-gpu` (19.99% 40–75 B only) | 92,832 | 2.5017 (`a65k`) | 2.6117 (`a65k`) | 199/360 (32/29/31/30/30) | Animal effect decays smoothly `+0.55/+0.60/+0.33/+0.21` at 4/6/10/24 B, `−0.01` at 32 B; nothing at 48–80 B despite training only on 40–75 B gaps. `log_spans` width does switch 1→2 at distance 32 (`connected_landmark.rs:95`), but a smooth decay fits as well as a step | PARTIAL (cliff unproven) |
| `honey-mix20-longgap-nopool95-r2-20261211` | `hexweave-gpu` (same corpus, `log_spans: false`, window 95) | 98,304 | — | — | not scorable (story pairs exceed the 95 B window) | Animal `+0.33/+0.54/+0.13/+0.09` at 4/6/10/24 B; at 32 B `+0.10±0.05` (pooled run: `−0.01±0.04`); 48 B `−0.00±0.04`; 80 B `+0.10±0.06`. Pronoun ≤ 0 at 4–11 B, ~0 beyond. Window also differs from the pooled run, so pooling is not isolated | FALSIFIED as the main cause: unpooling did not unlock 48–80 B transfer; at most a ~2σ hint at 32 B |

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

**Verdict: NOT INTERPRETABLE YET.** Eval symbols come from a pool disjoint from training (`tasks.py:118-124`) and each symbol hashes to its own embedding row (`tasks.py:58`), so eval symbols mostly hit untrained rows. Train loss 0.10 with ~50% held-out is memorisation; the design cannot measure transfer until symbols are shared and only *combinations* are held out. All cue effects are under 2σ, so no arm is a proven binder. StepJEPA beats its shuffled control on ID (+0.35 vs +0.02) but not the plain baseline on OOD. **Halting collapsed to 1.00 step** in both JEPA arms, so the second latent hop is never read out; the JEPA arm is effectively a one-step model. Next fix: a halting floor (min steps = hops) or a ponder prior, before judging StepJEPA on depth.

## 5. Future Experiments & Iteration Lineup (5 Options)

| # | Repo | Experiment | Hypothesis / Gate | Est. GPU Time |
|---:|---|---|---|---|
| **1** | `honey-world` | **Symbol-Level Procedural StepJEPA (`arm6..arm8`)** | 1 token per symbol (`vocab=4096`) + unified-backbone KV attention unlocks multi-hop variable binding (`ID` + `OOD h=3`) over byte-level tokenization. *(Running now)* | ~3 min |
| **2** | `hexweave-gpu` | **Extend `log_spans` Verbatim Zone (`32 B → 64 B`)** | Only if `nopool95` shows the decay is pooling-driven. Extending 1-byte verbatim rows to `64 B` (`+32` rows/window) directly tests unlocking `48 B` and `story-360-v5` without blowing the 512 MiB commit cap. | ~70 min |
| **3** | `hexweave-gpu` | **Lighter Unpooled Pilot (`window: 95, log_spans: false`)** | Zero-code-change causal test of the 32 B pooling cliff that fits cleanly under the default 512 MiB `core_owner` commit cap while still covering 48–80 B gaps. | ~60 min |
| **4** | `hexweave-gpu` | **Contrastive Long-Context Gain Emphasis (`g = s3 - min(s8, sc)`)** | Unlike raw `s4` (which up-weighted irreducible entropy and failed in Arm 3), weighting by `honey_emphasis_headroom.py`'s contrastive gain `g(t)` targets *only* long-context-decidable bytes in TinyStories. | ~70 min |
| **5** | `honey-world` | **Step-Level Latent Decoder + OOD Depth Curriculum (`h=2..4 → h=6`)** | Add on-demand step decoding (`z_t → step_k` tokens) and curriculum depth scaling to test whether StepJEPA generalizes to unseen reasoning depths (`h=5, 6`) while keeping `both_correct` high on disjoint symbols. | ~10 min |

## 2026-12-13 honey-world arms 16-17 (post layout fix, LM head)
| arm | seed | ID acc | OOD acc | ID cue effect (bits) | OOD cue effect (bits) |
|---|---|---|---|---|---|
| 16 fix_lm | 7 | 52.0% | 50.0% | +0.26 ± 0.24 | -0.12 ± 0.13 |
| 16 fix_lm | 11 | 51.2% | 52.0% | -0.05 ± 0.31 | +0.04 ± 0.24 |
| 17 fix_stepjepa_lm | 7 | 48.4% | 52.0% | -0.22 ± 0.21 | +0.03 ± 0.13 |
| 17 fix_stepjepa_lm | 11 | 43.8% | 48.0% | -0.39 ± 0.28 | +0.04 ± 0.20 |

Verdict: chance on both splits and seeds; the next-byte loss does not produce held-out binding. Source: work/runs/<arm>_<seed>/probe-{id,ood}.json (128 pairs each).

## 2026-12-14 honey-world arms 12-15 (symbol-level, LM head ± StepJEPA)

| arm | seed | ans / jepa | ID acc / both / eff±se / blind | OOD acc / both / eff±se / blind |
|---|---|---|---|---|
| 12 sym_shared_lm | 7 | 0.184 / 0.000 | 48.8% / 29/128 / +0.077±0.222 / 2.36 | 50.4% / 9/128 / -0.019±0.138 / 3.58 |
| 13 sym_shared_stepjepa_lm | 7 | 0.220 / 0.374 | 46.9% / 25/128 / -0.209±0.222 / 2.55 | 50.8% / 11/128 / -0.012±0.129 / 2.58 |
| 14 fix_baseline | 7 | 0.111 / 0.000 | 45.3% / 26/128 / -0.473±0.353 / 3.14 | 48.4% / 30/128 / -0.079±0.367 / 3.36 |
| 14 fix_baseline | 11 | 0.144 / 0.000 | 45.7% / 25/128 / -0.400±0.296 / 2.87 | 46.5% / 30/128 / -0.353±0.362 / 3.34 |
| 15 fix_stepjepa | 7 | 0.044 / 0.285 | 52.0% / 30/128 / +0.079±0.329 / 3.26 | 52.0% / 31/128 / -0.005±0.229 / 2.51 |
| 15 fix_stepjepa | 11 | 0.209 / 0.187 | 48.8% / 28/128 / -0.144±0.259 / 3.04 | 44.9% / 17/128 / -0.232±0.217 / 2.65 |

Verdict: chance across all arms and seeds. StepJEPA arms (13, 15) halting collapsed to ~1.00 steps,
so the second latent hop is never used. No arm exceeds 2σ cue effect on either split.
Arms 12-13 inference: token repetition loops; arm13 collapses to OOV token ids.
Arms 14-15 (no LM head): cannot generate; probe-only inference.

## 2026-12-14 honey-world text runs (8 configs, 1000 steps, window 256, flower-cross corpus)

| run | dev_bpb | paired | StepJEPA |
|---|---|---|---|
| text_lm_baseline_cross_s7 | 2.083 | yes | no |
| text_lm_baseline_cross_s11 | 2.080 | yes | no |
| text_lm_baseline_unpaired_s7 | 2.105 | no | no |
| text_lm_baseline_unpaired_s11 | 2.093 | no | no |
| text_stepjepa_lm_cross_s7 | 2.091 | yes | yes |
| text_stepjepa_lm_cross_s11 | 2.082 | yes | yes |
| text_stepjepa_lm_unpaired_s7 | 2.076 | no | yes |
| text_stepjepa_lm_unpaired_s11 | 2.087 | no | yes |

Cue-gap: no paired-vs-unpaired separation at any gap. StepJEPA shows +0.05 to +0.43 at 4-12B on s7
but zero at ≥20B on seed 7. No seed 11 cue-gap was recorded, so seed 11 is unmeasured. Both_right is 0-10/60 at all gaps. Inference:
greedy word-loops; nucleus near-words; no entity continuation in any run.
Verdict: StepJEPA does not improve far-gap binding over baseline on byte-level text.

## 2026-12-14 hexweave-gpu planted runs (98k anchors, paired + unpaired × seeds 7,11)

| run | 8B eff | 32B eff | 48B eff | 128B eff | 512B eff |
|---|---|---|---|---|---|
| planted-paired-s7 | +0.012 | +0.042 | +0.047 | +0.001 | +0.000 |
| planted-paired-s11 | +0.020 | +0.023 | +0.032 | +0.000 | +0.000 |
| planted-unpaired-s7 | +0.003 | +0.001 | -0.003 | -0.000 | -0.000 |
| planted-unpaired-s11 | +0.001 | -0.002 | -0.004 | -0.000 | -0.000 |

Paired shows +0.01 to +0.05 at 8-48B vs ~0 for unpaired, but within SE (0.001-0.004).
Both_right ≤ 2/60 across all runs. Inference: greedy word-loops; nucleus near-words; no entities.
Verdict: planted signal too weak at 98k; paired-unpaired difference within noise. No far-gap binding.

## 2026-12-14 hexweave-gpu flower/K arms (7 runs, 60-pair cue-gap)

| run | 6B eff | 48B eff | 128B eff | both_right (max) |
|---|---|---|---|---|
| flower-cross-393k | -0.144 | -0.010 | -0.001 | 0/60 |
| flower-cross-k1-98k | -0.023 | -0.010 | -0.009 | 0/60 |
| flower-cross-k4-98k-s7 | +0.853 | +0.140 | +0.145 | 10/60 (12B) |
| flower-cross-k4-98k-s11 | -0.185 | -0.125 | +0.055 | 6/60 (6B) |
| flower-cross-unpaired-393k | -0.090 | -0.002 | -0.006 | 0/60 |

K=4 s7 near-range signal (+0.85 at 6B) not replicated on s11 (-0.19). All runs ≤ 0 at ≥48B except
K=4 s7 which is +0.14 at 48B (SE 0.12, not significant). No far-gap binding in any run.
Verdict: flower corpus + K passes do not produce far cue use.

## 6. `honey-world` SADL + INTACT Arms (2026-12-14)

### SADL supply regularizer (arXiv 2611.21596)
One-sided Supply Regularizer: S(H, sg(Z)) = [log((q+eps)/(k+eps))]²₊ where q = demand capacity (endpoint
variance), k = min(excitation, transmission) of the encoder output H. Prevents the encoder's shared
component from dominating and entering the projector null space — root cause of representation collapse.

### INTACT intent-to-action (arXiv 2607.26056)
Both successor intent (z_{t+1} - z_t, training) and goal intent (sg(z_g) - z_t, deployment) use the same
typed predictor graph (`intent_predictor`). Intent loss: cosine alignment between successor and goal
intent directions per step, ensuring the representation is isomorphic between training and deployment.

### Arm 18-19 results (procedural, symbol-level, shared vocab, 1200 steps, RTX 4060)

| arm | seed | ans / jepa / sadl / intent | ID acc / both / eff±se / blind | OOD acc / both / eff±se / blind |
|---|---|---|---|---|
| 18 SADL | 7 | 0.232 / 0.459 / 0.171 / 0 | 52.3% / 32/128 / +0.044±0.247 / 2.71 | 48.0% / 24/128 / -0.250±0.167 / 1.92 |
| 18 SADL | 11 | 0.123 / 0.417 / 0.102 / 0 | 48.0% / 31/128 / -0.110±0.286 / 2.23 | 49.6% / 26/128 / +0.033±0.151 / 1.50 |
| 19 SADL+INTACT | 7 | 0.345 / 0.449 / 0.133 / 0.067 | 48.0% / 24/128 / -0.168±0.261 / 2.79 | 58.6% / 40/128 / +0.554±0.186 / 2.26 |
| 19 SADL+INTACT | 11 | 0.285 / 0.428 / 0.110 / 0.056 | 48.0% / 24/128 / -0.211±0.211 / 2.35 | 48.4% / 22/128 / +0.067±0.198 / 2.13 |

### Inference (arm18 s7, arm19 s7+s11)
- arm18 s7: `hag -> qom qom qom -> hag hag hag...` — echoes first binding, loops.
- arm19 s7: `hag -> qom . Q: -> mog mog mog mog -> pun pun -> -> -> mog ? ?` — echoes `pun`, which is
  already in the prompt, then loops. This is prompt echo, not evidence of binding.
- arm19 s11: step-2 decode contains `vus -> get` (correct) once; generated text loops after.

### Verdict
No arm shows a binding effect. Arm 19 seed 7 OOD (+0.554 ± 0.186 bits) is one positive cell of eight
across the four runs; seed 11 gives +0.067 on the same split, and both ID effects are negative.
The seed spread (about 0.49 bits) is as large as the effect, so it fails the two-seed evidence bar.
Halting is 1.00 steps in every arm, 12 through 19.
**Correction 2026-12-14 (later session):**
- An earlier version of this section called the arm 19 seed 7 cell "the first above-chance signal".
  It is not established; see above.
- The two losses are not reproductions of the papers. The "supply" term's excitation, transmission
  and demand are the author's guesses from a summary, and demand and supply are nearly the same
  quantity. The "intent" term has no action to predict and largely repeats the StepJEPA cosine loss.
- Arms 18 and 19 both add the supply term, so no run isolates the intent term; arm 17 is the
  closest comparison, not a matched control.

### Follow-up, 2026-12-14: losses removed, and the halting floor tested
**Correction 2026-12-14 (later session).**
- The `sadl_supply_loss` and `intent_loss` code has been removed from `src/honey_world/model.py` and `train.py`
  (the `model.py` and `train.py` of commit `235d3c0`, plus the halting floor). Arm 18 and 19 checkpoints no
  longer load with current code. Their numbers above stay as a record of runs whose losses were not the papers' methods.
- **Why SADL was not ported.** Measured with the paper's excitation score, equation 3
  (`work/probes/excitation-diagnostic.py`, output `excitation-diagnostic.txt`; 128 eval prompts; score checked
  on an isotropic batch, 0.94, and a rank-one batch, 0.04). Share of latent energy that is sample variation:
  random initialisation 3% (score 0.09); arms 16 s7/s11 91-93% (0.70-0.72); arms 17 s7/s11 59-65% (0.60-0.63);
  arm 15 s7 50-55% (0.31-0.33). The shared-component collapse that SADL treats is present at initialisation
  and is gone after 1,200 steps in every arm checked, so a supply regularizer has no measured deficit to fix here.
- **INTACT not ported.** Its method maps a latent intent to an action, and this task has no actions.

**Halting floor (`min_steps: 2`; controls are arms 16 and 17).** With the floor the readout puts no weight on
step 1.

| arm | seed | ID acc / both / eff±se / halt steps | OOD acc / both / eff±se / halt steps |
|---|---|---|---|
| arm20 LM | 7 | 45.3% / 19/128 / -0.163±0.236 / 2.00 | 46.9% / 1/128 / -0.185±0.132 / 2.32 |
| arm20 LM | 11 | 46.1% / 29/128 / -0.462±0.298 / 2.00 | 50.0% / 6/128 / -0.103±0.202 / 2.35 |
| arm21 StepJEPA+LM | 7 | 46.5% / 22/128 / -0.188±0.235 / 2.00 | 50.0% / 23/128 / -0.156±0.117 / 2.36 |
| arm21 StepJEPA+LM | 11 | 51.2% / 41/128 / +0.149±0.354 / 2.00 | 52.7% / 33/128 / +0.033±0.187 / 2.39 |

Verdict: the floor makes the model use step 2 (halt steps 2.00 on ID, 2.3-2.4 on OOD), and binding is still at
chance on both seeds, with and without the StepJEPA loss. So halting at one step is not the reason the arms sit
at chance. With the floor, StepJEPA+LM and LM differ by less than the seed spread.

## 2026-12-14 text arms: first results, and the geometry comparison
**Plain next-byte loss at 40,000 steps (control arm), both seeds finished.** Raw: `work/runs/text40k_lm_cross_s{7,11}`
(`report.json`, inference `work/probes/inference-text40k_lm_cross_s{7,11}.json`). 66 minutes each on the GPU with two runs in parallel.

| run | steps | dev bpb | excitation | effective rank of 256 | cue effect 4 B (both-right) | 48 B | 128 B |
|---|---:|---:|---:|---:|---|---|---|
| text_lm_baseline_cross_s7 | 1,000 | 2.083 | 0.257 | 24.1 | +0.16 (0/60) | +0.05 (0) | +0.02 (0) |
| text_lm_baseline_cross_s11 | 1,000 | 2.080 | 0.264 | 23.3 | +0.50 (0/60) | 0.00 (0) | +0.01 (0) |
| text40k_lm_cross_s7 | 40,000 | 1.063 | 0.536 | 66.6 | +1.60 (10/60) | +0.75 (4) | +0.32 (3) |
| text40k_lm_cross_s11 | 40,000 | 1.062 | 0.526 | 61.0 | +3.01 (10/60) | +1.03 (6) | +0.66 (2) |

Animal family, 60 pairs per cell. Geometry: final hidden state of 256 dev windows, `work/probes/text_geometry.py`
(output `text_geometry.txt`); random initialisation scores 0.177 with effective rank 19.3.

**Text.** Greedy continuations of the four fixed prompts are coherent story sentences that keep a named character
across sentences (for example "Once upon a time, there was a little boy named Tim. Tim loved to play with his toy cars.
One day, he saw a big tree with a hole in it."). They are formulaic (several prompts lead to "a big tree" and
"too small"), repeat phrases within a passage, and do not reach an ending.

**Reading.** Dev loss, the spread of the representation and the cue effect all rose together between 1,000 and 40,000
steps. That is consistent with the owner's conjecture that knowledge is a product of geometry and information, and it
does not test it, because two training times cannot separate cause from accompaniment. The cue effect is positive at
every gap on both seeds, but the unpaired 40,000-step control has not been run, so the rise may be an exposure effect
(section 2, `honey-mix20-unpaired-393k`). The dev bpb is not compared with hexweave-gpu runs: the dev text and scorer
have not been checked to match. The StepJEPA + LM arm at 40,000 steps was still training when this was written.

## 2026-12-14 text arms at 40,000 steps: all six runs, and the unpaired control
Raw: `work/runs/text40k_*/report.json`; geometry `work/probes/text_geometry.txt`. Plain next-byte loss unless named.
60 pairs per cell; "both" = both twins right at 48 B.

| run | seeds | dev bpb | pronoun 4 B | pronoun 48 B | pronoun 128 B | animal 48 B | excitation | effective rank |
|---|---|---:|---|---|---|---|---:|---:|
| LM, paired | 7 / 11 | 1.063 / 1.062 | +2.17 / +1.78 | +1.89±0.18 / +1.48±0.18 | +1.29±0.16 / +0.50±0.11 | +0.75 / +1.03 | 0.54 / 0.53 | 67 / 61 |
| LM, unpaired (control) | 7 / 11 | 1.069 / 1.068 | +3.07 / +2.82 | +1.93±0.16 / +1.85±0.17 | +1.23±0.12 / +1.06±0.13 | +0.74 / +0.53 | 0.53 / 0.52 | 63 / 59 |
| StepJEPA + LM, paired | 7 / 11 | 1.062 / 1.069 | +3.48 / +2.94 | +0.92±0.13 / +2.77±0.23 | +0.58±0.09 / +2.19±0.24 | +0.78 / +1.10 | 0.43 / 0.43 | 64 / 67 |

**Text.** All six runs write coherent story sentences that keep a named character across sentences, of the same
kind as the samples in the previous section. Verbatim, StepJEPA s7, prompt "Once upon a time": ", there was a
little boy named Tim. Tim loved to play with his toy cars. He would run and jump and catch the cars. One day, Tim saw
a big box on the table. He wanted to play with it, but he was too sm".

**Verdicts.**
- **The pronoun cue effect is an exposure effect, not name-pronoun pairing.** The unpaired control at 48 B gives
  +1.93 and +1.85 bits against the paired runs' +1.89 and +1.48. At 128 B the control gives +1.23 and +1.06
  against +1.29 and +0.50. This repeats the 2026-12-12 result for `honey-mix20-unpaired-393k` at a longer run.
- **StepJEPA gives no consistent gain over the plain model.** Dev bits per byte are the same. At 48 B the StepJEPA
  arm is lower on seed 7 (+0.92 against +1.89) and higher on seed 11 (+2.77 against +1.48); the two seeds disagree
  in direction, so there is no effect to claim.
- **Geometry.** The excitation score rises from about 0.26 to 0.53 with training, is the same for the paired and
  unpaired plain models, and is lower in the StepJEPA runs (0.43) while their effective rank is the same. The cue
  effect is equal for paired and unpaired runs with equal geometry, so this comparison gives no support to geometry
  explaining expression.

**hexweave-gpu 786k arms.** The first attempt on 2026-12-14 at 13:53-14:00 launched nothing: the tracked
`scripts/honey_queue.py` resolves its repo root two levels up from the script, so run from `scripts/` it started the
owner from the wrong directory and all three launches failed with "No module named scripts.core_owner"; the same
wrong root also made it ignore `wait_for_lock`. No core run started. Restarted at 17:20 from a copy at
`work/queues/` (log `work/queues/queue.log`); the first run is training. No result yet.

## 2026-12-15: bounded story and Wikipedia runs, 786k flower runs, and the tiled-core ladder
**Story and Wikipedia text models, 40,000 steps, plain next-byte loss, under the 3.5 GiB cap.** Raw: `work/runs/text40k_lm_{stories,wiki}_s{7,11}`.
- Stories: dev bits per byte 1.061 / 1.064 (seeds 7 / 11); peak commit 2.77 GiB; 27 minutes each.
- Wikipedia (WikiText train split, 10.3 MB): 1.782 / 1.763. Greedy continuation of a short encyclopaedia prompt is
  coherent ("... also known as the \" <unk> \" , and the \" <unk> \" . The south wall was a section of the church.").
- **Free-running text breaks down as the context fills.** Story model, seed 7, prompt plus a repeated filler sentence:
  141 bytes of context gives a coherent continuation; 291 bytes or more (the model sees the last 256) gives gibberish
  that then repeats ("Frorore fofiroly strearchaboplaned athisftiesin animonaled"). The Wikipedia model shows the same:
  clean from a 61-byte prompt, gibberish from a 304-byte one. Held-out loss on full 256-byte windows stays low, so the
  model predicts real text at every position but cannot continue its own text near the end of its window. Every sample
  in the brief is at most 200 bytes for this reason. Cause not established; the 256-byte window is the first suspect.
- Not measured: held-out loss by position; runs with a longer window.

**hexweave-gpu flower corpus at 786k anchors (pinned binary, about 6.4 GPU-hours each).** Raw: `hexweave-gpu/work/core-runs/honey-flower-cross-*786k*`, probes `work/probes/cue-gap60-*786k*`, `inference-*786k*`.

| run | dev bits per byte | pronoun cue effect 6 / 48 / 128 B | animal cue effect 6 B |
|---|---:|---|---|
| paired s7 | 1.825 | +0.07 / +0.01 / +0.00 | +0.23 |
| paired s11 | 1.801 | +0.05 / +0.01 / +0.00 | +0.29 |
| unpaired s7 (control) | 1.817 | -0.17 / -0.03 / -0.00 | -0.33 |
| paired 393k s7 (earlier) | 1.971 | not re-run | |

Held-out loss improved with the doubled training; the cue effect did not move. Greedy text is still short story
fragments that repeat ("there was a little giant named Spot. The looked at the giant and said, and the giant and said,").

**Tiled-core scale ladder (`honey_world.tiles`), 300 steps, two tiles resident, one seed.** Raw: `work/runs/tiles-ladder-k*-s7`.

| tiles | parameters | peak tiles resident | peak commit | 300 steps | dev bits per byte |
|---:|---:|---:|---:|---:|---:|
| 5 | 5.0 M | 2 | 2.60 GiB | 150 s | 3.91 |
| 21 | 20.7 M | 2 | 2.71 GiB | 590 s | 3.92 |
| 70 | 68.9 M | 2 | 3.25 GiB | 1,520 s | 3.97 |

Memory stays flat up to 21 million parameters and rises by about 0.5 GiB at 69 million. Time per step grows with the
number of tiles, because each tile a step visits is read from disk and written back when only two are resident. At
300 steps none of these models has learned anything (all output one repeated letter); the ladder measures memory and
time only. Not measured: more than two tiles resident, longer training, flower training on the tiled core.
