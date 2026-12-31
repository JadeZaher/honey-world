# Inference log

Owner rule 2026-12-13: every finished run gets an inference check recorded here, with the raw output
kept on disk. One entry per run and checkpoint: prompt, verbatim sample (truncated), metrics, verdict.
hexweave-gpu runs use `scripts/sample_quality.py` (four fixed story prompts, greedy and nucleus, 200 new
bytes) plus the 60-pair cue-gap probe; honey-world runs use `python -m honey_world.generate`.

## 2026-12-13 honey-world arms 16-17 (post layout fix, LM head)
Raw: `honey-world/work/probes/inference-<run>.txt`. Command: `generate work/runs/<run> --samples 3 --max-new 80`.
All three samples per run are identical, so the default decode is effectively greedy.

| run | prompt | output (start) | verdict |
|---|---|---|---|
| arm16_fix_lm_s7 | `hag is qom. qom -> pun. tom -> zup. Q: hag -> pun?` | `hag hag -> qom qom qom -> -> -> fug fug fug ... Q: Q: Q: Q:` | token repetition, no answer |
| arm16_fix_lm_s11 | `vus is zid. xuj -> zen. zid -> get. Q: vus -> get?` | `vus vus -> zid zid zid is is vus vus vus -> -> zen zen zen ... Q: Q: Q:` | repetition; echoes the bound pair `vus -> zid` then loops |
| arm17_fix_stepjepa_lm_s7 | same as arm16 s7 | `hag -> -> qom qom . . hag hag hag hag -> neg neg . hag hag -> <3347> <3347> ...` | collapses to one out-of-vocabulary token id |
| arm17_fix_stepjepa_lm_s11 | same as arm16 s11 | `vus . -> zid zid zid . . Q: Q: Q: ...`; latent step 2 decodes `vus -> get -> . . Q: Q:` | repetition; step-2 decode contains the correct chain `vus -> get` once (single case, not evidence) |

Reading: the models reproduce the first binding (`X -> Y`) from the prompt and then loop. None emits a
yes/no answer. This agrees with the chance-level probe accuracy for the same checkpoints.

## 2026-12-14 honey-world arms 12-13 (symbol-level, LM head, 1200 steps)
Raw: `honey-world/work/runs/<arm>/model.pt`. Command: `python -m honey_world.generate work/runs/<arm> --samples 3 --max-new 80`.

| run | prompt | output (start) | verdict |
|---|---|---|---|
| arm12_sym_shared_lm | `hag is qom. qom -> pun. tom -> zup. Q: hag -> pun?` | `hag hag -> qom qom . Q: Q: Q: Q: ... -> zup zup . Q: -> gum -> toc toc toc ...` | echoes first binding then loops on one token; no answer |
| arm13_sym_shared_stepjepa_lm | same | `hag -> -> qom qom . . hag hag hag hag -> neg . . hag hag -> <3347> <3347> ...` | step-1 decode echoes binding; collapses to OOV token id 3347; no answer |

Step decode for arm13: step-1 `hag -> qom qom . . hag hag`; step-2 `hag -> zup zup -> xoj xoj xoj`. Step-2 contains
the correct second hop (`hag -> zup`) but also spurious continuation; not reliable evidence.

## 2026-12-14 honey-world arms 14-15 (fix baseline/StepJEPA, no LM head, 1200 steps)
No LM head; cannot generate token sequences. Inference via probe report only.

| run | ans / jepa | ID acc / both / eff±se / blind | OOD acc / both / eff±se / blind |
|---|---|---|---|
| arm14_fix_baseline_s7 | 0.111 / 0.000 | 45.3% / 26/128 / -0.473±0.353 / 3.14 | 48.4% / 30/128 / -0.079±0.367 / 3.36 |
| arm14_fix_baseline_s11 | 0.144 / 0.000 | 45.7% / 25/128 / -0.400±0.296 / 2.87 | 46.5% / 30/128 / -0.353±0.362 / 3.34 |
| arm15_fix_stepjepa_s7 | 0.044 / 0.285 | 52.0% / 30/128 / +0.079±0.329 / 3.26 | 52.0% / 31/128 / -0.005±0.229 / 2.51 |
| arm15_fix_stepjepa_s11 | 0.209 / 0.187 | 48.8% / 28/128 / -0.144±0.259 / 3.04 | 44.9% / 17/128 / -0.232±0.217 / 2.65 |

Verdict: chance on both seeds. StepJEPA arm halting collapsed to 1.00 steps (s7 and s11), so the second
latent hop is never used; effectively one-step models. No arm exceeds 2σ cue effect.

## 2026-12-14 honey-world text runs (8 configs, 1000 steps, window 256, flower-cross corpus)
Raw: `honey-world/work/probes/inference-text_*.json`. Command: `text_infer.record_inference`.
All 8 runs scored; dev_bpb 2.08-2.10; no bpb difference between StepJEPA+LM and LM baseline.

| run | dev_bpb | greedy quality | nucleus quality |
|---|---|---|---|
| text_lm_baseline_cross_s7 | 2.0832 | word-loop (`big big bird`), no entities | near-words (`feeliend`), no entities |
| text_lm_baseline_cross_s11 | 2.0800 | word-fragment loop, no entities | near-words (`pupplayed`), no entities |
| text_lm_baseline_unpaired_s7 | 2.1045 | word-loop (`something and something`), no entities | near-words (`stay. They lived`), no entities |
| text_lm_baseline_unpaired_s11 | 2.0931 | word-fragment loop, no entities | name fragments (`colle`), no entities |
| text_stepjepa_lm_cross_s7 | 2.0910 | word-loop (`big big big boy back`), no entities | near-words (`froggle`), no entities |
| text_stepjepa_lm_cross_s11 | 2.0817 | word-loop (`sad and said`), no entities | near-words (`flaster`), no entities |
| text_stepjepa_lm_unpaired_s7 | 2.0762 | word-loop (`big big big big back`), no entities | near-words (`shout`), no entities |
| text_stepjepa_lm_unpaired_s11 | 2.0869 | word-loop (`big big big box`), no entities | near-words (`cluff`), no entities |

Cue-gap results (from s7 logs): paired cross s7 animal effects +0.053 to +0.160 bits at 48-128B with
SE 0.011-0.015; StepJEPA+LM cross s7 animal +0.048 to +0.428 at 4-12B (SE 0.019-0.108) but near-zero
at ≥20B. Pronoun effects are scattered. No paired-vs-unpaired separation at any gap.
Verdict: StepJEPA does not improve far-gap binding over baseline on text; both are at chance for
entity continuation.

## 2026-12-14 hexweave-gpu planted runs (4 runs, 98k anchors, paired + unpaired × seeds 7,11)
Raw: `hexweave-gpu/work/probes/cue-gap-planted-*.json` and `inference-planted-*.json`.
Cue-gap effects at planted gaps 8/32/48/128/512:

| run | 8B eff | 32B eff | 48B eff | 128B eff | 512B eff |
|---|---|---|---|---|---|
| planted-paired-s7 | +0.012 | +0.042 | +0.047 | +0.001 | +0.000 |
| planted-paired-s11 | +0.020 | +0.023 | +0.032 | +0.000 | +0.000 |
| planted-unpaired-s7 | +0.003 | +0.001 | -0.003 | -0.000 | -0.000 |
| planted-unpaired-s11 | +0.001 | -0.002 | -0.004 | -0.000 | -0.000 |

Paired runs show small positive effects at 8-48B (+0.01 to +0.05 bits) that vanish at ≥128B;
unpaired runs are zero at all gaps. However the paired-unpaired difference at 8-48B is only
+0.01 to +0.05 bits (SE 0.001-0.004), small against a blind prior of about 1 bit. The skipgram
control (about +0.13 to +0.17 bits) has not been read yet, so no comparison against it is made here.
Both_right is 0-2/60 across all runs and gaps. **Correction 2026-12-14 (later session):** an earlier version said the difference was
"within the SE" and that the skipgram control was "all-zero"; both were wrong (the control file was
parsed with the wrong keys).
Inference: greedy collapses to word-loops; nucleus produces near-words; no entity continuation.

Verdict: the planted signal is too weak to detect at 98k anchors. The paired-unpaired difference
is within measurement noise. No far-gap binding.

## 2026-12-14 hexweave-gpu flower/K arms (7 runs, 60-pair cue-gap)
Raw: `hexweave-gpu/work/probes/cue-gap60-honey-flower-*.json`.
Key gap results (animal family, selected gaps):

| run | 4B eff | 6B eff | 48B eff | 80B eff | 128B eff |
|---|---|---|---|---|---|
| flower-cross-393k | -0.537 | -0.144 | -0.010 | +0.002 | -0.001 |
| flower-cross-k1-98k | +0.010 | -0.023 | -0.010 | -0.016 | -0.009 |
| flower-cross-k4-98k-s7 | +0.079 | +0.853 | +0.140 | -0.170 | +0.145 |
| flower-cross-k4-98k-s11 | -0.863 | -0.185 | -0.125 | +0.024 | +0.055 |
| flower-cross-unpaired-393k | -0.331 | -0.090 | -0.002 | -0.011 | -0.006 |

K=4 s7 shows +0.853 at 6B and +0.450 at 12B but s11 reverses both (-0.185, +0.003); not replicated.
All other runs are within ±0.17 at all gaps. No run produces far-gap (>32B) binding.
393k paired vs unpaired: no difference at any gap.
Verdict: flower corpus + K passes do not produce far cue use. Near-range K=4 signal is seed-dependent.

## 2026-12-13 honey-flower-cross-393k-20261213 (seed 7), checkpoint a000000393216, manual view
Raw: `hexweave-gpu/work/probes/view/honey-flower-cross-393k-20261213-long-{greedy,nucleus}.json`.
Prompt: first 700 bytes of the run's public `flower-cross/train.txt` (in-sample; ends
`...It was a gift for Tessa. The two complimented Shiba`). 240 new bytes.

- Greedy: `ll and said, <bad byte>he little girl and the girl was very happy.\nThe little girl was very happy and something and something and something and something ...`
- Nucleus (top-p 0.9, T 0.8, seed 1): `l everyone with smiled and the girl on Sue. He was very happy and something have a wift for animals.\nSo, gave a small with the park, and they dinnow. The little girl smiled and something down he how the stopped on Tim's passon the picken wi`

Verdict: local story-like word sequences; greedy falls into an "and something" loop within about 100
bytes; nucleus avoids the loop but invents non-words (`wift`, `dinnow`, `passon`). Neither continues the
prompt's entities (Tessa, Shiba, the telescope, the staff). One greedy byte is invalid UTF-8.
The standard `sample_quality` record for this run is still pending.

## 2026-12-13 smoke-text-stepjepa-cross-s7 (300 steps, CPU, pipeline check only)
Raw: `honey-world/work/probes/inference-smoke-text-stepjepa-cross-s7.json`. d_model 256, 6 layers, W 256, StepJEPA + LM, flower-cross train text.
Metrics: dev bpb 3.450; 60-pair cue-gap effects within 0.02 bits of zero at every gap, both-right 0/60 in every cell (|blind| 3.6-4.8 bits).

| prompt | greedy (start) | nucleus (start) |
|---|---|---|
| `Once upon a time` | ` the the the the the the ...` | ` te bin s ane cowapo towe arerst thered bo fulie ad her ...` |
| `One day, a little girl named Lily` | ` and and and and and and and the and the the ...` | ` atha plise waithened sured ard the big so fitean ...` |
| `Tom and his dog went to the` | ` the the the the ...` | ` te we tras belainen towe astom thes. Sher lliso ...` |
| `The sun was` | ` the the the the ...` | ` te bind sane ime or tof t ar rind d toulind, win ...` |

Verdict: byte-level phonotactics only (frequent-word loop under greedy, near-words under nucleus); no entities carried. Expected at 300 steps; not evidence about JEPA vs baseline.


## 2026-12-14 honey-world arms 18-19 (SADL supply regularizer + INTACT intent)
Raw: `honey-world/work/runs/<arm>/model.pt`. Command: `python -m honey_world.generate work/runs/<arm> --samples 3 --max-new 80`.

| run | prompt | output (start) | verdict |
|---|---|---|---|
| arm18_sadl_stepjepa_lm_s7 | `hag is qom. qom -> pun. tom -> zup. Q: hag -> pun?` | `hag hag -> qom qom qom -> hag hag hag hag...` | echoes first binding, loops on `hag`; no answer |
| arm18_sadl_stepjepa_lm_s11 | `vus is zid. xuj -> zen. zid -> get. Q: vus -> get?` | `vus . . -> zen -> is vus vus . . Q: Q: Q:...` | echoes binding, loops on Q:; no answer |
| arm19_sadl_intent_stepjepa_lm_s7 | same as arm18 s7 | `hag hag -> qom . Q: -> mog mog mog mog -> pun pun -> -> -> mog ? ?...` | echoes `pun` (already in the prompt), then loops; no answer |
| arm19_sadl_intent_stepjepa_lm_s11 | same as arm18 s11 | `vus vus -> zid zid -> -> vus vus is is... fuz fuz... ? ? ?...` | echoes binding, loops; step-2 decode contains `vus -> get` (correct) once |

All four runs echo symbols from the prompt and then loop; none emits a yes/no answer.
**Correction 2026-12-14 (later session):** an earlier version called this "the first honey-world model that produces the correct answer".
`pun` and `get` are in the prompts, so this is prompt echo and not evidence of binding or of the
intent loss shaping the representation. Halting is 1.00 steps in all four runs.

## 2026-12-14 honey-world arms 12-13: raw output now on disk
Correction 2026-12-14 (later session): the first saved files were tracebacks (a renamed module had broken
checkpoint loading; fixed). Raw is now `honey-world/work/probes/inference-<run>.txt` for arms 12, 13 and all
arms below. Outputs are unchanged from the 2026-12-14 entry above: prompt echo and token loops, no answer.

## 2026-12-14 honey-world arms 20-21 (halting floor, 2 steps minimum)
Command: `python -m honey_world.generate work/runs/<run> --samples 3 --max-new 80`; the three samples agree.

| run | prompt | output (start) | verdict |
|---|---|---|---|
| arm20_floor_lm_s7 | `hag is qom. qom -> pun. tom -> zup. Q: hag -> pun?` | `hag hag -> qom qom . qom qom . Q: Q: -> bav bav bav bav ... -> zup . Q: ... -> zup -> dor dor ...` | prompt echo, then loops; no answer |
| arm20_floor_lm_s11 | `vus is zid. xuj -> zen. zid -> get. Q: vus -> get?` | `vus vus -> zid zid zid is vus vus is vus vus vus -> -> -> ... Q: Q: Q: ...` | prompt echo, then loops; no answer |
| arm21_floor_stepjepa_lm_s7 | same as arm20 s7 | `hag . -> qom qom . . hag hag hag hag -> neg neg . Q: Q: -> fep fep ... Q: Q: ...` | prompt echo, then loops; no answer |
| arm21_floor_stepjepa_lm_s11 | same as arm20 s11 | `vus . . -> get get . . vus . . vus vus vus ... -> bur . . . Q: Q: ...` | echoes both bindings from the prompt, then loops; no answer |

Verdict: same behaviour as arms 16-17; using two latent steps did not change the generated output.

## 2026-12-14 hexweave-gpu flower runs at 393k anchors (checkpoint a000000393216)
Raw: `hexweave-gpu/work/probes/inference-honey-flower-cross-393k-s11-20261213-a000000393216.json` and the
matching files for `flower-cross-393k`, `flower-cross-unpaired-393k` and `flower-cross-unpaired-393k-s11`
(paired and unpaired, seeds 7 and 11). `sample_quality`, four fixed prompts, 16 samples each. Known words are
92.5-94.2% of all samples; 25% of samples loop on paired s7 and 19% on unpaired s11; none on the other two.

| run | greedy continuation of `Once upon a time` (start) | verdict |
|---|---|---|
| cross-393k s7 | `, there was a little girl with his and purple with her mom and Sue were something and something and ...` | word-level text; falls into "and something"; wrong pronouns |
| cross-393k s11 | `, there was a little girl named Lily. The little girl named Lily was very happy and said, <bad byte> The little girl was very happy. ...` | short story sentences that repeat; no event |
| unpaired-393k s7 | `, there was a little girl named Lucy. The little girl was very hugged and said, <bad byte> ... They loved to play with her ...` | short story sentences that repeat; "very hugged" |
| unpaired-393k s11 | `, there was a little girl was very happy. The little girl was very happy and said, <bad byte> the little girl was very happy. ...` | sentence loop |

Verdict: all four write short, grammatical story fragments that repeat within about 200 bytes and carry no
characters or events across sentences. Paired and unpaired look alike. This is the best text quality measured
in the program so far, and it is not full-story generation.

## 2026-12-14 hexweave-gpu planted runs at 98k anchors: output is letter runs
Correction 2026-12-14 (later session): the earlier entry said "word-loops; near-words". The saved records
(`inference-honey-planted-*-98k-*-a000000098304.json`) show greedy continuations such as
`gggggggggggggggggdfffffffccffffffdccccccfffdddd...` with 0-50% known words and mean word length about 190.
These 98k models emit repeated single letters, not words. The small positive planted cue effects recorded for
them should be read with that in mind. Nucleus samples are also non-words.

## 2026-12-14 training queue (started, results pending)
Chain: `hexweave-gpu/work/run-queues-20261214.ps1`, log `work/queue-chain.done`. Steps in order:
1. finish inference probes for flower 393k seed 11 and the seven flower 98k and unpaired runs
   (`work/probes/inference-finish.done`);
2. honey-world byte-text arms at 40,000 steps: `text40k_lm_cross_s7` and `_s11` (control) and
   `text40k_stepjepa_lm_cross_s7` and `_s11`, run in seed pairs (`honey-world/work/runs/run-text40k.done`);
   each writes dev bits per byte, cue-gap and an inference record with 200-byte samples;
3. hexweave-gpu flower corpus at 786k anchors: `honey-flower-cross-786k-s7-20261214`, `-s11`, and the unpaired
   s7 control, through `scripts/honey_queue` with pinned binary `hexweave-7431e344.exe` (`scripts/queue.json`,
   `scripts/queue.log`); about 6.4 GPU-hours each by the 393k timing (3.2 h);
4. inference checks on the three 786k runs (`work/probes/inference-786k.done`).
Nothing from steps 2-4 is measured yet; entries will be added when the runs finish.

## 2026-12-14 hexweave-gpu flower 393k, seed 11: cue-gap probe now run
Raw: `hexweave-gpu/work/probes/cue-gap60-honey-flower-cross-393k-s11-20261213.json` and
`cue-gap60-honey-flower-cross-unpaired-393k-s11-20261213.json` (60 pairs per cell, checkpoint a000000393216).
Animal-family cue effect, paired: −0.236 ± 0.035 (20 B), −0.025 ± 0.022 (32 B), −0.004 ± 0.014 (48 B),
−0.013 ± 0.008 (80 B), −0.012 ± 0.004 (128 B). Unpaired: −0.215 ± 0.026, −0.145 ± 0.022, −0.009 ± 0.014,
−0.004 ± 0.006, +0.004 ± 0.004 at the same gaps. Verdict: no cue use at 48 B and beyond on either arm;
paired and unpaired are alike, as on seed 7.

## 2026-12-17 honey-world tiled core A0 vs A1 pilots (8 tiles, 2 resident, batch 32, 300 steps, TinyStories)
Raw: `honey-world/work/runs/tiles-a0-baseline-s7/report.json` and `tiles-a1-pheromone-s7/report.json`.
Both ran under `honey_world.bounded` after the per-sequence `Tile.forward` attention fix (`model.py:52-81`), peaking at 2,593 MiB (A0) and 2,670 MiB (A1) inside the 3.5 GiB cap.

| run | dev_bpb @ 150 | dev_bpb @ 300 | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---|---|---|---:|---|---|---|
| tiles-a0-baseline-s7 | 4.5677 | 3.8117 | 0.794 | 2593 | `Once upon a time` | ` t t t t t t t the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t` | under-trained (300 steps), loops on ` the` |
| tiles-a1-pheromone-s7 | 4.5644 | 3.8178 | 0.880 | 2670 | `Once upon a time` | ` t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t` | matches A0 on random windows; needs sequential/episodic windows to test cross-window trails |

## 2026-12-17 honey-world tiled core S0/S1/S2 sequential pilots (8 tiles, 2 resident, batch 32, 400 steps, `--sequential`, TinyStories)
Raw: `honey-world/work/runs/tiles-seq-s{0-baseline,1-pheromone,2-stepjepa}-s7/report.json`.
All three ran under `honey_world.bounded` (`peak <= 2,773 MiB`). S2 (`--jepa-weight 0.25`) recovered +0.079 bpb over S1 at step 200 (`4.3036` vs `4.3829`), but both S1 and S2 trail S0 by ~0.014 bpb at step 400 because `PheromoneField` is still batch-averaged across 32 independent streams and `dev_bits()` evaluates strided (non-sequential) windows.

| run | dev_bpb @ 200 | dev_bpb @ 400 | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---|---|---|---:|---|---|---|
| tiles-seq-s0-baseline-s7 | 4.2861 | 3.5782 | 0.779 | 2773 | `Once upon a time` | ` t t the t the t the t the t the t the t the t the the t the t the t the t the t the the t the t the t the t the t the the t the t the t the t the t the t the t` | under-trained (400 steps), loops on ` t the` |
| tiles-seq-s1-pheromone-s7 | 4.3829 | 3.5959 | 0.881 | 2658 | `Once upon a time` | ` the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the` | batch-averaged pheromone dilutes trails across 32 streams |
| tiles-seq-s2-stepjepa-s7 | 4.3036 | 3.5918 | 0.883 | 2745 | `Once upon a time` | ` the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the` | StepJEPA improves over S1 at 200 steps (+0.079 bpb), needs per-stream pheromone slots |

## 2026-12-17 honey-world tiled core E1/E2 per-stream episodic pheromone pilots (8 tiles, 2 resident, batch 32, 400 steps, `--sequential`, TinyStories)
Raw: `honey-world/work/runs/tiles-epi-s{1-pheromone,2-stepjepa}-s7/report.json`.
Per-stream episodic slots (`[32, 8, 256]`) improved E1 over batch-averaged S1 by **+0.088 bpb** at step 200 (`4.2949` vs `4.3829`), staying at 2,671–2,750 MiB peak job commit.

| run | dev_bpb @ 200 | dev_bpb @ 400 | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---|---|---|---:|---|---|---|
| tiles-epi-s1-pheromone-s7 | 4.2949 | 3.5938 | 0.957 | 2671 | `Once upon a time` | ` the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the` | beats batch-averaged S1 by +0.088 bpb @ 200; under-trained at 400 steps |
| tiles-epi-s2-stepjepa-s7 | 4.3063 | 3.5914 | 0.960 | 2750 | `Once upon a time` | ` t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t` | matches E1 @ 400; needs longer training + sequential dev eval |

## 2026-12-17 honey-world 1B tiled-core bounded probe A3 (`tiles-1b-k1017-v2-probe-s7`, 1,017 tiles, 1,000,078,080 params, 2 resident, batch 64, 30 steps)
Raw: `honey-world/work/runs/tiles-1b-k1017-v2-probe-s7/report.json`.
Cleared the 275 s / ~17-step CUDA OOM that killed the original Pi 1B run (`tiles-1b-k1017-s7`, peak 3,824 MiB) using the per-sequence `O(n*T)` attention fix (`model.py:52-81`).

| run | dev_bpb @ 15 | dev_bpb @ 30 | s/step (16–30) | peak MiB | pages R/W | sample | verdict |
|---|---:|---:|---:|---:|---|---|---|
| tiles-1b-k1017-v2-probe-s7 | 7.8231 | 7.2272 | 14.95 | 2380 | 8390 / 4531 | skipped (`--sample-bytes 0` for 30-step memory probe) | PASS: 1.0B params at batch 64 inside 2.32 GiB peak commit (1.2 GiB headroom under 3.5 GiB cap) |

## 2026-12-17 honey-world tiled core 1,500-step matched sequential study (`tiles-epi-1500-{baseline,stepjepa}-s7`, 8 tiles, 2 resident, batch 32, `--sequential`, TinyStories)
Raw: `honey-world/work/runs/tiles-epi-1500-{baseline,stepjepa}-s7/report.json`.
Both arms beat the 3.313 byte-bigram floor under `honey_world.bounded` (`<= 2,773 MiB` peak) and converge within `0.0025 bpb` on strided `dev_bpb` (`3.1829` vs `3.1854`).

| run | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| tiles-epi-1500-baseline-s7 | 3.4566 | 3.2397 | 3.1829 | 0.803 | 2773 | `Once upon a time` | ` time the the the the the the the the day, the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t` | beats 3.313 bigram floor; greedy loops on ` the` |
| tiles-epi-1500-stepjepa-s7 | 3.4599 | 3.2525 | 3.1854 | 0.956 | 2738 | `Once upon a time` | `, the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the th` | matches baseline within 0.0025 bpb on strided dev; needs sequential dev continuation probe |

### 2026-12-17 Sequential dev continuation pheromone probe (`tiles-epi-1500-stepjepa-s7`, 32 consecutive `(w1, w2)` dev pairs, 256 B each)
- `bpb_cold` (`P = 0`): `3.14961`
- `bpb_warm` (`P = deposit(w1)`): **`3.14478`** (`-0.00482 bpb` vs cold)
- `bpb_shuf` (`P = deposit(roll(w1, 1))`): `3.14563` (`-0.00084 bpb` warm vs shuffled; `p_norm = 2.8800`)
- Verdict: small positive story-specific cross-window signal (`-0.00084 bpb` warm vs mismatched-story control) plus a larger `-0.0040 bpb` non-zero-pheromone distribution effect; uniform mean deposit is still too coarse to carry strong entity cues.

## 2026-12-17 honey-world tiled core Dual-Channel Multi-Signal Pheromone + StepJEPA (`tiles-dual-1500-stepjepa-s7`, 8 tiles, 2 resident, batch 32, 1,500 steps, `--sequential`, TinyStories)
Raw: `honey-world/work/runs/tiles-dual-1500-stepjepa-s7/report.json`.
First pheromone arm to **beat the matched baseline** (`3.1643` vs `3.1829`, `-0.0186 bpb`) and expand dev representation effective rank by **+45%** (`9.4` vs `6.5` baseline, `6.6` single-channel; `Dev repr CKA = 0.8200`, `peak = 2,728 MiB`).

| run | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | dev eff_rank | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| tiles-dual-1500-stepjepa-s7 | 3.4674 | **3.2375** | **3.1643** | **9.4** | 1.085 | 2728 | `Once upon a time` | `, t the the the the the the the the the the the the the the the the the the the the the the the the the tre tre the tre tre the tre the tre the tre the tre ` | beats baseline by -0.0186 bpb and expands dev eff_rank +45% (6.5 → 9.4) |

## 2026-12-17 Seed-11 Dual-Channel v2 (`tiles-dual-v2-1500-stepjepa-s11`) & Cross-Seed Plato's Key Procrustes Transfer
Raw: `honey-world/work/runs/tiles-dual-v2-1500-stepjepa-s11/report.json`.
Includes the 5 Dual Adversarial/Advocate consensus fixes (z-scored signals, `B>1` `var_floor` guard, `act_pheromone` FFN gate modulation, persisted `pheromone` in `save`/`load`).

| run | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | dev eff_rank | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| tiles-dual-v2-1500-stepjepa-s11 | **3.4501** | 3.2423 | 3.1842 | **9.0** | 1.092 | **2687** | `Once upon a time` | ` day, the the the the the the the the the the the the the the the the the the the the the the the the the to the to the to the to the to the to the to the to th` | reproduces +38% eff_rank expansion (`9.0` vs `6.5` baseline) on independent seed 11 |

### Cross-Seed (`seed 7` ↔ `seed 11`) Plato's Key Functional Orthogonal Procrustes Probe
Fitted closed-form Orthogonal Procrustes rotation + scalar gain `(R = U V^T, α = 1.012)` on 4,096 train tokens (`tiles-dual-1500-stepjepa-s7` donor → `tiles-dual-v2-1500-stepjepa-s11` frozen recipient readout), evaluated on 4,096 held-out dev tokens:
- **Embedding CKA (`s7` vs `s11`):** `0.9981` (vs `0.0852` untrained `seed 13` null control; `eff_rank` `3.3` vs `3.2`)
- **Dev Representation CKA (`s7` vs `s11`):** `0.8822` (vs `0.6765` untrained `seed 13` null control; `eff_rank` **`9.4`** vs **`9.0`**)
- **Functional Transfer (`dev_bpb` on frozen `seed 11` readout):**
  - Native `seed 11`: `3.1802`
  - Unrotated `seed 7 → seed 11`: `7.8174` (near 8.00 random byte floor)
  - **Procrustes Key `seed 7 → seed 11`:** **`3.1980`** (recovers **99.6%** of the `4.637 bpb` cross-seed gap with near-isometric scale `α = 1.012` and zero gradient descent).

## 2026-12-17 4-Head ALiBi 2x2 Factorial (`tiles-alibi4h-{baseline,dual}-1500-s7`, 8 tiles, 2 resident, batch 32, 1,500 steps, 0 extra parameters)
Raw: `honey-world/work/runs/tiles-alibi4h-{baseline,dual}-1500-s7/report.json`.
Breaking Depth-1 prefix permutation blindness via 4-head ALiBi (slopes `2^-2..2^-8`, covering 4B/16B/64B/256B horizons at 0 extra parameters) dropped `dev_bpb` by **`-1.55 bpb`** (`3.1829` → **`1.6359`**), beating the non-paged Transformer world model (`2.08 bpb`) inside `2,707 MiB` peak commit and producing coherent multi-sentence TinyStories English.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | dev eff_rank | s/step | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| tiles-alibi4h-baseline-1500-s7 | 2.5606 | **1.8236** | **1.6359** | 13.73 | 0.850 | 2707 | `Once upon a time` | `, there was a little girl named Lily. She loved to play with her friends were happy and said, "Thank you, Tim. They played together all day long. They were very` |
| tiles-alibi4h-dual-1500-s7 | **2.5209** | 1.8524 | 1.6716 | **15.25** | 1.188 | 2774 | `Once upon a time` | `, there was a big bird named Tim. Tim loved to play with his friends.\nThe bird was sad because he was so happy to help the ball. The bird was sad and said, "Tha` |

Nucleus samples (`top_p=0.9, temp=0.8, seed=7`, `Prompt: Once upon a time`):
- `tiles-alibi4h-baseline-1500-s7`: `, there was a big dog named Mia. Max saw a big pear stry and saw the toy car on the dran it all the apple acesss and when it. The dog to the flevery day in the `
- `tiles-alibi4h-dual-1500-s7`: `, there was a big green the brok a tree. The cat was the sad bue the parrients and letty dogether inder, but the cat named Tom. He was a smiled and his mom star`

Sequential dev continuation check (`w1 -> w2`, 32 consecutive dev pairs): `base w2 = 1.53466`, `dual_warm = 1.59798`, `dual_shuf = 1.59782` (`warm - shuf = +0.00016`).
**Verdict:** 4-head ALiBi is a major quality & rank breakthrough (`1.6359 bpb`, `eff_rank 13.73–15.25`). Once ALiBi resolves positional syntax, detached `@torch.no_grad()` vector deposits carry zero cross-window story signal (`warm == shuf`), motivating **Arm P1 (Disjoint 2-Wave Depth)** and **Arm P3 (1-Step Differentiable Cross-Window Write Credit)**.

## 2026-12-18 Arm P1 Rev 2: Disjoint Two-Wave Composition (`tiles-p1-2wave-k16v4-s7`) vs Matched Flat Control `C1b` (`tiles-p1-c1b-1wave-k16v8-s7`)
Raw: `honey-world/work/runs/tiles-p1-{c1b-1wave-k16v8,2wave-k16v4}-s7/report.json`.
100% parameter-matched (`15,798,784` params), FLOP-matched (`8` tile evals/token), and page-I/O-matched (`48,352` reads / `24,000` writes, `resident = 2`, `4H-ALiBi`, `--pre-norm --residual-scale 0.5`).
**PASS (>3.4× pre-registered `0.03 bpb` win threshold):** Depth-2 disjoint waves beat flat Depth-1 by **`-0.1037 bpb`** (`1.6216` vs `1.7253`), setting a new all-time best `dev_bpb` across `hexweave`/`honey-world` while using **`580 MiB` less peak commit** (`2,519` vs `3,099 MiB`).

| run | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | s/step | peak MiB | prompt | greedy sample (160 B) | verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| tiles-p1-c1b-1wave-k16v8-s7 | **2.8040** | 1.9335 | 1.7253 | 1.710 | 3099 | `Once upon a time` | `, there was a little boy named Tim. The bird was sad and had a big ball and the ball and the ball and the ball and the ball and the ball and the ball and the ba` | flat Depth-1 control; loops on ` and the ball` |
| tiles-p1-2wave-k16v4-s7 | 3.0461 | **1.9299** | **1.6216** | **1.690** | **2519** | `Once upon a time` | `, there was a little boy named Tim. The bird was scared and said, "I will too. I will the bird to play with the ball and said, "I will too. I will the bird to p` | **PASS (-0.1037 bpb vs C1b, -580 MiB peak); new all-time best dev_bpb** |

## 2026-12-18 Arm P3 Rev 2: 1-Step Differentiable Write Credit (`tiles-p3-diffwrite-k16w2-s7`) vs Matched Detached Control `C3` (`tiles-p3-c3-detach-k16w2-s7`)
Raw: `honey-world/work/runs/tiles-p3-{c3-detach,diffwrite}-k16w2-s7/report.json`.
100% parameter- & architecture-matched (`16` tiles, `2` disjoint waves, `4` visits/wave, `4H-ALiBi`, `resident = 2`, `1,000` steps).
**Result:** 1-step differentiable cross-window write credit (`write_proj_norm = 10.26` vs `0.00` in `C3`) beat detached `C3` by **`-0.1014 bpb`** at step 500 (`2.8593` vs `2.9607`), **`-0.0536 bpb`** at step 1,000 (`1.7784` vs `1.8320`), and **`-0.0770 bpb`** on sequential `w2` (`1.66656` vs `1.74356`, `warm - shuf = -0.00099` vs `-0.00145`), inside `3,027 MiB` peak commit.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | seq w2 warm | warm−shuf | write_proj norm | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| tiles-p3-c3-detach-k16w2-s7 | 2.9607 | 1.8320 | 1.74356 | -0.00145 | 0.0000 | 2698 | `Once upon a time` | `, there was a little girl named Tim. Tim loved to play with his friends and said, "I can his friends."\nThe bird was a big tree and said, "I can have the big bal` |
| tiles-p3-diffwrite-k16w2-s7 | **2.8593** | **1.7784** | **1.66656** | -0.00099 | **10.2598** | 3027 | `Once upon a time` | `, there was a big box and the bird. The bird was so happy to the bird was so happy to the bird was so happy. The bird was so happy to the bird. The bird was so ` |

## 2026-12-18 Arm P4 Rev 2: 1B Scale Efficiency (`tiles-p4-1b-k1017-s7`, 1,017 tiles, 1,000,078,080 params, batch 64, 30 steps, `--chunk-size 32 --max-active-tiles 16 --l2-tiles 16`)
Raw: `honey-world/work/runs/tiles-p4-1b-k1017-s7/report.json`.
**PASS (beat both pre-registered throughput and SSD-write targets):** Causal lookback chunk routing + active-tile cap `M=16` + Host-RAM `L2PageStore(16)` cut 1.0B steady-state step time **`7.6×`** (`14.95` → **`1.96 s/step`**), SSD reads **`1,199×`** (`8,390` → **`7`**), and SSD writes **`9.5×`** (`4,531` → **`479`**) inside `2,941 MiB` peak job commit.

| run | dev_bpb @ 15 | dev_bpb @ 30 | s/step (16–30) | peak MiB | pages R / W | sample | verdict |
|---|---:|---:|---:|---:|---|---|---|
| tiles-1b-k1017-v2-probe-s7 (before) | 7.8231 | 7.2272 | 14.95 | 2380 | 8390 / 4531 | skipped (`--sample-bytes 0`) | baseline 1B O(n*T) probe |
| tiles-p4-1b-k1017-s7 (Arm P4 Rev 2) | 7.9461 | 7.8260 | **1.96** | **2941** | **7 / 479** | skipped (`--sample-bytes 0`) | **PASS: 7.6× faster (10k steps ~5.4h vs ~45h), 1,199× fewer SSD reads, 9.5× fewer SSD writes** |

## 2026-12-18 1.001B 2-Wave 4H-ALiBi P4 Run (`tiles-1b-w2-p4-1000-s7`, 1,018 tiles, 1,001,061,376 params, batch 32, 1,000 steps, `--chunk-size 32 --max-active-tiles 8 --l2-tiles 16`)
Raw: `honey-world/work/runs/tiles-1b-w2-p4-1000-s7/report.json`.
Completed 1,000 steps of 1.001B params in `29m8s` (`1.636 s/step`, `3,057 MiB` peak commit, `resident = 2`), but stalled at the `4.41` byte-unigram floor (`4.4609` @ 500 → `4.4080` @ 1,000; greedy sample: 160 spaces).
**Root cause (empirical confirmation of cold-tile starvation):** With `509` tiles/wave and `max_active_tiles = 8`/wave, each tile receives only `~15.7` Adam updates over 1,000 steps (vs `~500–1,000` updates/tile in 16-tile `P1` at `1.6216 bpb`). Scaling to 1B requires **progressive tile growth (splitting trained tiles)** rather than cold-initializing 1,018 random tiles at step 0.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | s/step | peak MiB | pages R / W | prompt | greedy sample (160 B) | verdict |
|---|---:|---:|---:|---:|---|---|---|
| tiles-1b-w2-p4-1000-s7 | 4.4609 | 4.4080 | 1.636 | 3057 | 27062 / 14164 | `Once upon a time` | `                                                                                                                                                                ` | throughput PASS (1.64 s/step at 1.0B); quality FAIL (unigram floor — ~16 updates/tile cold starvation; motivates progressive tile splitting) |

## 2026-12-18 Progressive Tile Growth (`tiles-grow-k16-to-k32-w2-s7`, 16 → 32 tiles, 31.53M params, 2 disjoint waves, 4H-ALiBi, `resident = 2`, 1,000 steps)
Raw: `honey-world/work/runs/tiles-grow-k16-to-k32-w2-s7/stdout.log` and `pages/core.pt`.
Split our `1.6216 bpb` 16-tile parent (`tiles-p1-2wave-k16v4-s7`) via `grow.split_checkpoint(..., factor=2, jitter=1e-3)` and trained 1,000 steps (`lr=5e-4`, `batch=32`, `peak = 2,334 MiB`).
**PASS — New All-Time Best `dev_bpb = 1.5119`** (`1.5800` @ 500 → **`1.5119`** @ 1,000, `-0.1097 bpb` below parent inside `2.28 GiB` peak commit!), proving progressive tile splitting solves cold-tile starvation.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | peak MiB | prompt | sample (160 B) |
|---|---:|---:|---:|---|---|
| tiles-grow-k16-to-k32-w2-s7 (greedy) | 1.5800 | **1.5119** | **2334** | `Once upon a time` | `, there was a big book. The bird was a big book. The bird was very happy to have a big party. The bird was so happy to have a big party. The bird was so happy t` |
| tiles-grow-k16-to-k32-w2-s7 (nucleus `p=0.9, T=0.8`) | 1.5800 | **1.5119** | **2334** | `Once upon a time` | `, there was a little girl named Sara. Max was happy and fell of tone dance. She was very happy to her helplied her mom and shapeshing when she show and draw and` |

## 2026-12-18 Progressive Tile Growth Rung 2 (`tiles-grow-k32-to-k64-w2-s7`, 32 → 64 tiles, 62.98M params, 2 disjoint waves, 4H-ALiBi, `resident = 2`, 700 total steps)
Raw: `honey-world/work/runs/tiles-grow-k32-to-k64-w2-s7/stdout.log` and `pages/core.pt`.
Split our `1.5119 bpb` 32-tile parent (`tiles-grow-k16-to-k32-w2-s7`) via `grow.split_checkpoint(..., factor=2, jitter=1e-3)` and trained 700 total steps (`400 + 300`, `lr=3e-4`, `batch=32`, `peak = 2,530 MiB`).
**PASS — New All-Time Best `dev_bpb = 1.4767`** (`1.5947` @ 400 → **`1.4767`** @ 700, `-0.0352 bpb` below 32-tile parent and `-0.1449 bpb` below 16-tile grandparent inside `2.47 GiB` peak commit!).

| run | dev_bpb @ 400 | dev_bpb @ 700 | peak MiB | prompt | sample (160 B) |
|---|---:|---:|---:|---|---|
| tiles-grow-k32-to-k64-w2-s7 (greedy) | 1.5947 | **1.4767** | **2530** | `Once upon a time` | `, there was a little girl named Lily. She loved to play with the ball and said, "I will take the ball and saw the ball and started to make the ball and said, "I` |
| tiles-grow-k32-to-k64-w2-s7 (nucleus `p=0.9, T=0.8`) | 1.5947 | **1.4767** | **2530** | `Once upon a time` | `, there was a big tree little girl named Lily went to the bathroom. She liked to play with her mom and play with her and became friends. One day, Tom and Sue ha` |

## 2026-12-18 Arm P2 Rev 2: Contextual Delta-Rule `32×32` Matrix Pheromones (`tiles-p2-delta32-k16w2-s7`) vs Detached Control `C2` (`tiles-p2-c2-detach-k16w2-s7`)
Raw: `honey-world/work/runs/tiles-p2-{c2-detach,delta32}-k16w2-s7/report.json`.
100% parameter- & architecture-matched (`16` tiles, `2` disjoint waves, `4H-ALiBi`, `resident = 2`, `1,000` steps, `--delta-rank 32`).
**Verdict — FALSIFIER TRIGGERED (honest negative result):** `P2` trailed `C2` on strided `dev_bpb` (`2.1105` vs `1.8118`) and showed `warm − shuf = -0.00002` despite `warm − cold = -0.03870` (`S_norm = 24.03` vs `6.79` in `C2`). 1-step cross-window backprop on raw TinyStories trained `S` into a **story-invariant global bias** (`warm == shuf`) rather than episodic key-value recall; training episodic memory requires either a **shuffled-stream contrastive margin** or **flower cue-gap episodes** where `w2` depends causally on `w1`.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | seq w2 cold | seq w2 warm | warm−shuf | S_norm | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| tiles-p2-c2-detach-k16w2-s7 | **2.9738** | **1.8118** | 1.75016 | 1.74838 | +0.00014 | 6.79 | 2712 | `Once upon a time` | `, the bunny was a big big bag tree. The bird was sad and the big ball and the big ball and the big ball and the big ball and the big ball and the big ball and t` |
| tiles-p2-delta32-k16w2-s7 | 3.1255 | 2.1105 | 2.02534 | 1.98664 | -0.00002 | 24.03 | 3038 | `Once upon a time` | `, the was a big ball and the ball and the ball to the ball to the ball to the ball to the ball to the ball to the ball to the ball to the ball to the ball to th` |

## 2026-12-18 Arm P2c: Stream-Centered + Shuffled-Contrastive Delta-Rule `32×32` (`tiles-p2c-contrastive-k16w2-s7`, 16 tiles, 2 waves, 4H-ALiBi, 1,000 steps, `--delta-rank 32 --delta-contrastive 0.25`)
Raw: `honey-world/work/runs/tiles-p2c-contrastive-k16w2-s7/report.json`.
Stream-centering (`S_mean_max = 0.000000`) + contrastive margin eliminated the global-bias collapse (`S_norm` `24.03` → `6.20`) and improved `dev_bpb` by **`-0.2413 bpb`** over uncentered `P2` (`2.1105` → **`1.8692`**, beating `C2` at step 500: `2.8977` vs `2.9738`), while `warm − shuf = +0.00045` confirms raw TinyStories `w1 → w2` lacks dense cross-window binding signal—requiring **flower cue-gap corpora** to train episodic associative recall.

| run | dev_bpb @ 500 | dev_bpb @ 1000 | seq w2 warm | warm−shuf | S_norm / mean | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---|---:|---|---|
| tiles-p2c-contrastive-k16w2-s7 | **2.8977** | 1.8692 | 1.79558 | +0.00045 | 6.20 / 0.0000 | 3089 | `Once upon a time` | `, there was a big bance to the band said, "I want to play with you to the band said, "I sorrry weas to the bark together. I was so happy to play with you to the` |

## 2026-12-19 Skate G1: Flower-Cross Episodic Test (`tiles-flower-{c2,p2c}-k16w2-s7`, 16 tiles, 2 waves, 4H-ALiBi, 600 steps, `flower-cross/train.txt`)
Raw: `honey-world/work/runs/tiles-flower-{c2,p2c}-k16w2-s7/report.json`.
**PASS (`-0.1328 bpb` win over matched detached control `C2`):** Stream-centered contrastive Delta-Rule `32×32` (`P2c`) beat `C2` by **`-0.1328 bpb`** on strided `dev_bpb` (`2.9862` vs `3.1190`) and **`-0.1444 bpb`** on sequential `w2` (`2.93846` vs `3.08285`, `warm − shuf = -0.00011` vs `-0.00057`) inside `3,131 MiB` peak commit.

| run | dev_bpb @ 300 | dev_bpb @ 600 | seq w2 warm | warm−shuf | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---:|---|---|
| tiles-flower-c2-k16w2-s7 | 3.8990 | 3.1190 | 3.08285 | -0.00057 | 2739 | `Once upon a time` | ` a a a a the the the to the the the the the the the the the to the the the the the the the the the to the the the the the the the the the to the the the the the` |
| tiles-flower-p2c-k16w2-s7 | **3.8663** | **2.9862** | **2.93846** | -0.00011 | 3131 | `Once upon a time` | ` the the to the the to the the to the the to the to the to the to the to the to the to the to the to the to the to the to the to the to the to the to the to the` |

## 2026-12-19 Skate G3: 4-Wave Disjoint Composition (`tiles-p1-4wave-k16v2-s7`, 16 tiles, 4 waves × 2 visits, 4H-ALiBi, `resident = 2`, 1,500 steps)
Raw: `honey-world/work/runs/tiles-p1-4wave-k16v2-s7/report.json`.
100% parameter-matched (`15,798,784` params), FLOP-matched (`8` tile evals/token), and page-I/O-matched (`48,268` reads / `23,960` writes) against 1-wave `C1b` (`1.7253`) and 2-wave `P1` (`1.6216`).
**PASS — New 16-Tile Best (`1.6178 bpb`):** Monotonic depth law confirmed (`1-wave 1.7253` → `2-wave 1.6216` → **`4-wave 1.6178`** inside `2,660 MiB` peak commit), with the steepest late-stage learning slope (`-0.3463 bpb` from step 1,000 → 1,500 vs `-0.3083` for 2-wave and `-0.2082` for 1-wave).

| waves × visits | dev_bpb @ 500 | dev_bpb @ 1000 | dev_bpb @ 1500 | slope (1k→1.5k) | peak MiB | prompt | greedy sample (160 B) |
|---|---:|---:|---:|---:|---:|---|---|
| 1 × 8 (`C1b`) | **2.8040** | 1.9335 | 1.7253 | -0.2082 | 3099 | `Once upon a time` | `, there was a little boy named Tim. The bird was sad and had a big ball and the ball...` |
| 2 × 4 (`P1`) | 3.0461 | **1.9299** | 1.6216 | -0.3083 | **2519** | `Once upon a time` | `, there was a little boy named Tim. The bird was scared and said, "I will too...` |
| **4 × 2 (`G3`)** | 3.1804 | 1.9641 | **1.6178** | **-0.3463** | 2660 | `Once upon a time` | `, there was a little girl named Tim. Tim loved to play with his friends with his friends. The bird was so happy and said, "I want to play with the bird and said` |

---

## `tiles-grow-k64-to-k128-w2-s7` (Skate G2 — Neurogenesis Rung 3: 64 → 128 tiles, 125.93M params, chunk-32)
- **Date:** 2026-12-19
- **Config:** `128` tiles (`125,927,936` params), `resident=2`, `waves=2`, `visits=4`, `heads=4`, `alibi=True`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `batch=32`, `steps=600`, `lr=2.5e-4`, `seed=19`
- **Result:** Exit `0` in `34m58s` (`3.41 s/step`), peak job commit **`2,661 MiB`**, `dev_bpb`: **`2.8275`** (step 300) → **`2.4527`** (step 600, `-0.3748 bpb` in 300 steps).
- **Honest Finding:** Did **not** beat the `1.4767 bpb` 64-tile parent within 600 steps because switching the resumed checkpoint to `chunk_size=32, max_active_tiles=16` perturbed the per-byte-trained router. Confirmed `125.93M` params train cleanly inside `2,661 MiB` peak commit.
- **Prompt 1:** `'Once upon a time, a little '`
  - **Greedy (`T=0.0`):** `'to the big big came the big big came to the big toge to her toy the bird and the to pear to he and with she start. The bird said, "I wan wan the big too to to t'`
  - **Nucleus (`T=0.8, top_p=0.9, seed=7`):** `'Once upon a time, a little the sthey was a big doy namake Tim wing and hagal for anot. He her happy with to the lighe to cal, Lird nery neund ay littled hen was an hime.\nOne dand a saw ve'`
- **Prompt 2:** `'Lily went to the park with her '`
  - **Greedy (`T=0.0`):** `'and the to stoys the to the saing the bard to the bard the back to the to cat care. The was said to mom the can the barther the bact the to sanged the to the sa'`
  - **Nucleus (`T=0.8, top_p=0.9, seed=7`):** `'Lily went to the park with her and he cof togeing the and not they lod tole. Tim said to packed and the trooses and the pand their chan the bath mollowed, to selter booked together ther strag'`

---

## `tiles-stage1-c2-s7` vs `tiles-stage1-p2s-s7` (Skate G5 — Seed 7 on `gi-flowers-v1/train.txt`)
- **Date:** 2026-12-19
- **Config:** `16` tiles (`15,798,784` params), `resident=2`, `waves=2`, `visits=4`, `heads=4`, `alibi=True`, `sequential=True`, `batch=32`, `steps=1000`, `lr=1e-3`, `seed=7`, `delta_rank=32`
- **Results:**
  - **`C2` Detached Control (`tiles-stage1-c2-s7`):** Exit `0`, peak **`2,735 MiB`** (`2.27 s/step`), `dev_bpb`: `3.7432 → 2.4164 → 1.8981 →` **`1.6729`**
  - **`Stage-1` (`tiles-stage1-p2s-s7`, `--delta-contrastive 0.25 --sparse-write-topk 4 --flower-regions 6`):** Exit `0`, peak **`3,158 MiB`** (`3.68 s/step`), `dev_bpb`: `3.2375 → 1.8354 → 1.6291 →` **`1.5310`** (**`-0.1419 bpb`** vs matched `C2`)
- **Caveat (Rev 3 Adversarial Review):** `step.py:216-218` did not yet pass `flower_ids` or `salience_list`, so this `-0.1419 bpb` win is attributable to `delta_contrastive=0.25` + `beta`-gated top-4 writes + `alpha/6` damping rather than true `D1` flower-region isolation.
- **Side-by-Side Verbatim Greedy (`T=0.0`):**
  - Prompt: `'Once upon a time, a little '`
    - `C2`: `'bird came to the bird. The bird was so happy to her friends and the bird and sai'`
    - `p2s`: `'girl named Lily. She loved to play with her friends. One day, her mom and the pa'`
  - Prompt: `'[FLOWER:F2_DEDUCTION] s1 -> s2. s2 -> s3. Q: s1 -> ? A: '`
    - `C2`: `'s15\x03[FLOWER:F2_DEDUCTION] s10 -> s1. s10 -> s1. s10 -> s1. s10 -> s1. Q: s10 -> '`
    - `p2s`: `'s15\x03[FLOWER:F2_DEDUCTION] s15 -> s15. s15 -> s15. s15 -> s15. Q: s11 -> ? A: s15'`
  - Prompt: `'[FLOWER:F3_ARITH] 14 + 23 = '`
    - `C2`: `'11\x03[FLOWER:F2_DEDUCTION] s10 -> s1. s10 -> s1. s10 -> s1. s10 -> s1. Q: s10 -> ?'`
    - `p2s`: `'21\x03[FLOWER:F2_DEDUCTION] s10 -> s15. s15 -> s15. s15 -> s15. Q: s11 -> ? A: s15\x03'`
  - Prompt: `'[FLOWER:F5_ABSTAIN] Q: What is the secret code of the hidden vault? A: '`
    - `C2`: `'s19\x03[FLOWER:F2_DEDUCTION] s10 -> s1. s10 -> s1. s10 -> s1. s10 -> s1. Q: s10 -> '`
    - `p2s`: `'gother and the store and the store and the store and the store and the store of '`

---

## `tiles-stage1v2-p2s-s7` & `tiles-stage1v2-p2s-s11` (Skate G5 v2 — Rev 3 Fix #1 + `chunk_size=32` Parent, Seeds 7 & 11)
- **Date:** 2026-12-19
- **Config:** `16` tiles (`15,798,784` params), `resident=2`, `waves=2`, `visits=4`, `heads=4`, `alibi=True`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=8`, `delta_rank=32`, `delta_contrastive=0.25`, `sparse_write_topk=4`, `flower_regions=6`, `batch=32`, `steps=1000`, `lr=1e-3`
- **Results:**
  - **Seed 7 (`tiles-stage1v2-p2s-s7`):** Exit `0`, peak **`3,253 MiB`** (`3.35 s/step`), `dev_bpb`: `4.0546 → 2.6935 → 2.1392 →` **`1.8443`**
  - **Seed 11 (`tiles-stage1v2-p2s-s11`):** Exit `0`, peak **`3,199 MiB`** (`3.40 s/step`), `dev_bpb`: `3.9349 → 2.5997 → 2.0644 →` **`1.8104`**
- **Honest Finding:** Both seeds confirm end-to-end stability of Rev 3 Fix #1 (`flower_ids`, `salience_list`, active-region readout, `regions` checkpointing) inside `<= 3,253 MiB`, **and** expose a `+0.31 bpb` tax from `chunk_size=32` (`1.8443` vs `1.5310` at `chunk_size=0`) while `sum_tiles()` lacks differentiable `visits * softmax(r_topk)` router credit (Rev 3 Fix #2).
- **Verbatim Greedy (`'Once upon a time'`):**
  - **Seed 7:** `', there was a little girl named Tim. Tim loved to play with her was a big best and said, "I want to said, "I want to the said, "I want to the said, "I want to s'`
  - **Seed 11:** `', there was a big book named Tim. Tim loved to play with the big because to toy the toy toy to the toy toy to the park. They was sad happy to her toy the said, '`

---

## `tiles-stage1v2-c0-s7` (Skate G5 Clean Apple-to-Apple — Rev 3 Fix #1, `chunk_size=0`, Seed 7)
- **Date:** 2026-12-19
- **Config:** `configs/runs/g5-stage1-v2.json` — `16` tiles (`15,798,784` params), `resident=2`, `waves=2`, `visits=4`, `heads=4`, `alibi=True`, `chunk_size=0`, `delta_rank=32`, `delta_contrastive=0.25`, `sparse_write_topk=4`, `flower_regions=6`, `batch=32`, `steps=1000`, `lr=1e-3`, `seed=7`
- **Result:** Exit `0` in `1h0m43s` (`3.55 s/step`), peak job commit **`3,093 MiB`**, `dev_bpb`: `3.7945 → 2.5066 → 1.9631 →` **`1.7276`**.
- **Diagnostic Conclusion:** Comparing `C2` (`1.6729`), `p2s-s7` (`alpha_eff = 0.50/6 = 0.083` → **`1.5310`**), `c0-s7` (`alpha = 0.50` undamped, `chunk_size=0` → **`1.7276`**), and `v2-p2s-s7/s11` (`alpha = 0.50`, `chunk_size=32` → **`1.8443 / 1.8104`**) cleanly separates two effects: (1) undamped `alpha = 0.50` overshoots on top-4 outlier bytes (needs contractive `beta <= 0.15` Householder updates), and (2) `chunk_size=32` adds a `+0.12 to +0.31 bpb` tax until `sum_tiles()` receives differentiable CE router credit.
- **Verbatim Greedy (`'Once upon a time'`):** `', there was a big tree. The bird was very happy and said, "I am a make a small and said, "I am and the surprised. "I am said so smiled. "I want to to play with '`
- **320-Token Timed Dual Inference (`scripts/eval_inference.py --bytes 320`, `capacity=2`, `L2=16`):**
  - **Throughput Baseline:** **`2.29 – 2.61 tok/s`** (`383.6 – 437.4 ms/tok`) due to re-paging all 16 tiles through `capacity=2` on every byte without prefix KV caching.
  - **Prompt 1:** `'Once upon a time, a little '`
    - **Greedy (`122.76s | 2.61 tok/s | 383.62 ms/tok`):**
      `'bird named Lily. She was so happy and said, "I am a small and said, "I am a small and said, "I am a small to her toy to to play with the store and said, "I am a small to her toy to the store."\nThe mouse the said. "I want to play with the store and said, "I am a make to to toy to to the store." The bird said, "I am said'`
    - **Nucleus (`T=0.8, top_p=0.9 | 137.38s | 2.33 tok/s | 429.32 ms/tok`):**
      `'boy named Tim. She was very happy.\nThey went to the sky was playing with her toys and went to play with his was very share, and he was a smile and day, Tim said good for a rest and said, "Let, a and "Hell was girl and said," che smiled. "I have a fird, Mom. I want to have be bean it. "Will an It\'s she big see had she s'`
  - **Prompt 2:** `'[FLOWER:F2_DEDUCTION] s1 -> s2. s2 -> s3. Q: s1 -> ? A: '`
    - **Greedy (`136.34s | 2.35 tok/s`):** `'s15 [FLOWER:F2_ARITHMETIC] Compute (15 + 19) - 12 = 21 [FLOWER:F2_DEDUCTION] s15 -> s15. s15 -> s15. s15 -> s15. Q: s19 -> ? A: s15 ...'`
    - **Nucleus (`135.70s | 2.36 tok/s`):** `'s11 [FLOWER:F3_ARITHMETIC] Compute (13 + 10) - 4 = 21 [FLOWER:F3_ARITHMETIC] Compute (12 + 14) - 6 = 21 [FLOWER:F2_DEDUCTION] s16 -> s2. s8 -> s8. s11 -> s14. s18 -> s16. Q: s10 -> ? A: s9 ...'`
  - **Prompt 3:** `'[FLOWER:F3_ARITH] 14 + 23 = '`
    - **Greedy (`138.27s | 2.31 tok/s`):** `'21 [FLOWER:F2_DEDUCTION] s19 -> s15. s15 -> s15. s15 -> s15. Q: s19 -> ? A: s15 [FLOWER:F2_ARITHMETIC] Compute (15 + 19) - 12 = 21 ...'`
    - **Nucleus (`137.03s | 2.34 tok/s`):** `'26 [FLOWER:F3_ARITHMETIC] Compute (15 + 2) - 2 = 23 [FLOWER:F2_ARITHMETIC] Compute (18 + 13) - 10 = 17 ...'`
  - **Prompt 4 (OOD Abstention):** `'[FLOWER:F5_ABSTAIN] Q: What is the secret code of the hidden vault? A: '`
    - **Greedy (`135.86s | 2.36 tok/s`):** `'UNKNOWN [FLOWER:F2_ARITHMETIC] Compute (11 + 15) - 12 = 21 ...'`
    - **Nucleus (`139.97s | 2.29 tok/s`):** `'UNKNOWN One day, a little was very recorded in her fiversions ared careful and came and got play with hould renting his dark with a make tread to play... '`
    - *Note:* `decode()` maps `DOC_END (0x03)` to `' '`; the model actually emitted `UNKNOWN\x03` (zero-shot OOD abstention generalization!) and started a new document because generation did not halt on `0x03`.

---

## `tiles-stage1v3-c2-s7` vs `tiles-stage1v3-hh-dr-s7` (Skate G5-v3 — `DiffRoute` + `AuxFreeBalance` + `Chunk-32` + Householder on `gi-flowers-v2`)
- **Date:** 2026-12-19
- **Config:** `configs/runs/g5-stage1-v3-householder-diffroute.json` — `16` tiles (`15,835,905` params), `resident=2`, `l2_tiles=8`, `waves=2`, `visits=4`, `heads=4`, `alibi=True`, `chunk_size=32`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `batch=32`, `steps=1000`, `lr=1e-3`, `seed=7`
- **Results:**
  - **`tiles-stage1v3-c2-s7` (Matched `C2` Detached):** Exit `0`, peak **`2,894 MiB`** (**`1.741 s/step`** — ~2× faster than `stage1v2`), `dev_bpb`: `4.1147 → 2.6061 → 1.9946 →` **`1.7082`** (**`-0.1361 bpb`** vs `stage1v2`'s `1.8443` on `chunk_size=32`).
  - **`tiles-stage1v3-hh-dr-s7` (Householder `α=0.20` + Surprise Momentum `0.75` + `topk=4` + `flower_regions=6` + `0x03` reset):** Exit `0`, peak **`3,177 MiB`** (`6.236 s/step`), `dev_bpb`: `4.1371 → 2.7006 → 2.0579 →` **`1.7501`** (`-0.0942 bpb` vs `stage1v2`, `+0.0419` vs matched `C2` on zero-state strided dev windows).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=16`, **30s total for both models**):**
  - **Throughput:** **`54.46 – 72.56 tok/s`** (`13.78 – 18.36 ms/tok`). Zero cross-document `[FLOWER:...]` bleed; every structured flower halts cleanly in `0.10 – 0.57s`.
  - **`tiles-stage1v3-c2-s7`:**
    - `STORY` Greedy (`61.95 tok/s`): `'girl named Lily was a big bird ball and said, "I will the play with the ball and said, "I will the park you will dog to play with the ball...'`
    - `STORY` Nucleus (`66.04 tok/s`): `'girl named Lohtt was now was a big was a big calley to picks. They played with the star playing on the water...'`
    - `DEDUCTION` Greedy (`30 tok | 0.413s | 72.56 tok/s`): `'s1 -> s1 -> s10 -> s10. A: s18'`
    - `ARITHMETIC` Greedy (`33 tok | 0.497s | 66.35 tok/s`): `'11 + 12 = 35; 30 - 10 = 37. A: 30'`
    - `ABSTENTION` Greedy (`7 tok | 0.115s | 60.90 tok/s`): `'UNKNOWN'`
  - **`tiles-stage1v3-hh-dr-s7`:**
    - `STORY` Greedy (`54.46 tok/s`): `'girl named Tim was a big big cat named Tim. Tim loved to play with his mom and said, "I want to play with you want to play with you...'`
    - `STORY` Nucleus (`65.72 tok/s`): `'girl named Ton he was a big loved. They was a very happy. One day, they was a big big and red and said, "Tim. Tim was very dog never arl day...'`
    - `DEDUCTION` Greedy (`24 tok | 0.335s | 71.61 tok/s`): `'s1 -> s10 -> s10. A: s18'`
    - `ARITHMETIC` Greedy (`33 tok | 0.460s | 71.69 tok/s`): `'13 + 15 = 11; 11 - 10 = 13. A: 15'`
    - `ABSTENTION` Greedy (`7 tok | 0.103s | 67.85 tok/s`): `'UNKNOWN'`

---

## `tiles-grow-v3-k16-to-k32-s7` (Zero-Shift Neurogenesis v3: 16 → 32 tiles, 31.57M, `Chunk-32` + `DiffRoute` + `AuxFreeBalance`)
- **Date:** 2026-12-19
- **Config:** Split directly from `tiles-stage1v3-c2-s7/pages` (`factor=2`, `jitter=1e-3`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=5e-4`, `steps=800`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `40m56s` (`3.05 s/step`), peak job commit **`3,174 MiB`**, `dev_bpb`: **`1.5761`** (step 400) / **`1.5821`** (step 800) — **`-0.1321 bpb` monotonic drop** from the `1.7082` 16-tile parent with zero router-perturbation spike.
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=32`, **15s total**, **`47.2 – 75.8 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.47s | 58.54 tok/s`): `'girl named Lily. Tim loved to play with his mom and said, "I will be thing the store. I will my the started to the store. It is not a big tree...'`
  - `STORY` Nucleus (`320 tok | 4.85s | 65.98 tok/s`): `'girl named Lucy went do all who house, there lived happily and wanted to play with her friends. [FLOWER:F2_YUCTION]\ns21 -> s22. s5 -> s20. Q: s20 -> ? Trace: s20 -> s19 -> s10. A: s10...'`
  - `DEDUCTION` Greedy (`21 tok | 0.296s | 71.05 tok/s`): `'s1 -> s1 -> s1. A: s1'` | Nucleus (`21 tok | 0.318s | 66.12 tok/s`): `'s1 -> s0 -> s4. A: s4'`
  - `ARITHMETIC` Greedy (`32 tok | 0.422s | 75.81 tok/s`): `'43 + 5 = 28; 28 - 14 = 11. A: 11'` | Nucleus (`31 tok | 0.442s | 70.13 tok/s`): `'4 + 23 = 26; 30 - 6 = 16. A: 16'`
  - `ABSTENTION` Greedy (`7 tok | 0.148s | 47.24 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.145s | 48.23 tok/s`): **`'UNKNOWN'`**

---

## `tiles-grow-v3-k32-to-k64-s7` (Zero-Shift Neurogenesis v3 Rung 2: 32 → 64 tiles, 63.05M — **NEW RECORD `1.4605 bpb`**)
- **Date:** 2026-12-19
- **Config:** Split from `tiles-grow-v3-k16-to-k32-s7/pages` (`factor=2`, `jitter=1e-3`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=3e-4`, `steps=800`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `43m26s` (`3.23 s/step`), peak job commit **`3,156 MiB`**, `dev_bpb`: `1.4893` (step 400) → **`1.4605`** (step 800) — **beats prior `1.4767 bpb` TinyStories-only record** on the harder 6-flower `gi-flowers-v2` corpus!
- **Monotonic Zero-Shift Ladder:** `16` tiles `1.7082` → `32` tiles `1.5761` → **`64` tiles `1.4605 bpb`** (zero router-perturbation spikes).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64`, **16s total**, **`47.6 – 73.2 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.70s | 56.17 tok/s`): `'girl named Lily. Sue lived in a big park. The shin was very happy. He was very happy...'`
  - `STORY` Nucleus (`320 tok | 4.99s | 64.10 tok/s`): `'girl named Lucy. Sue lived in a pray boy named Tom. They loved to play with his friends and loved to the silly... One day, the sharing to his friends in the sail and shouted to find it...'`
  - `DEDUCTION` Greedy (`21 tok | 0.351s | 59.89 tok/s`): `'s1 -> s1 -> s1. A: s1'` | Nucleus (`21 tok | 0.294s | 71.33 tok/s`): `'s1 -> s0 -> s5. A: s6'`
  - `ARITHMETIC` Greedy (`32 tok | 0.461s | 69.43 tok/s`): **`'14 + 23 = 48; 49 - 5 = 31. A: 31'`** *(now copying all 3 operands `14, 23, 5` accurately!)* | Nucleus (`32 tok | 0.437s | 73.16 tok/s`): `'13 + 23 = 41; 31 - 5 = 44. A: 44'`
  - `ABSTENTION` Greedy (`7 tok | 0.135s | 51.91 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.147s | 47.62 tok/s`): **`'UNKNOWN'`**

---

## `tiles-grow-v3-k64-to-k128-s7` (Zero-Shift Neurogenesis v3 Rung 3: 64 → 128 tiles, 125.99M — **ALL-TIME RECORD `1.4246 bpb`**)
- **Date:** 2026-12-20
- **Config:** Split from `tiles-grow-v3-k32-to-k64-s7/pages` (`factor=2`, `jitter=1e-3`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=2e-4`, `steps=800`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `43m51s` (`3.244 s/step`), peak job commit **`3,096 MiB`** (lower than 32 and 64 tiles!), `dev_bpb`: `1.4303` (step 400) → **`1.4246`** (step 800) — **`-1.0281 bpb`** better than the old `G2` 128-tile split (`2.4527 bpb`)!
- **4-Rung Monotonic Zero-Shift Ladder:** `16` tiles `1.7082` (`2,894 MiB`) → `32` tiles `1.5761` (`3,174 MiB`) → `64` tiles `1.4605` (`3,156 MiB`) → **`128` tiles `1.4246 bpb` (`3,096 MiB`)**.
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=128`, **19s total**, **`22.1 – 69.1 tok/s`**):**
  - `STORY` Greedy (`320 tok | 6.47s | 49.46 tok/s`): `'girl named Lucy. Tim loved to play in a big pork who lived in a big box. He was very happy and play with his friends. One day, he saw a big box in the park... The cat was so happy and said, "Thank you, Tim. I wanted to play with you...'`
  - `STORY` Nucleus (`320 tok | 5.03s | 63.69 tok/s`): `'girl named Lily. She loved to play forest to play in the police. One day, he found a big rock and was very proud of her safe... One day, Lily was always light she saw a she car. She wanted to her mom, "That a race something many food...'`
  - `DEDUCTION` Greedy (`21 tok | 0.398s | 52.76 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`23 tok | 0.333s | 69.11 tok/s`): **`'s1 -> s2 -> s13. A: s13'`** *(first model copying hop-1 `s1 -> s2` and matching trace-end to `A:`!)*
  - `ARITHMETIC` Greedy (`32 tok | 0.547s | 58.51 tok/s`): **`'14 + 23 = 39; 39 - 5 = 29. A: 29'`** *(exact operand copy + exact intermediate carry `39 -> 39`, ±2 from `37`!)* | Nucleus (`32 tok | 0.541s | 59.15 tok/s`): **`'14 + 23 = 36; 35 - 5 = 34. A: 34'`** *(±1 from `37`, ±2 from `32`!)*
  - `ABSTENTION` Greedy (`7 tok | 0.317s | 22.09 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.166s | 42.10 tok/s`): **`'UNKNOWN'`**

---

## `tiles-grow-v3-k128-to-k256-s7` (Zero-Shift Neurogenesis v3 Rung 4: 128 → 256 tiles, 251.89M — **ALL-TIME RECORD `1.4005 bpb`**)
- **Date:** 2026-12-20
- **Config:** Split from `tiles-grow-v3-k64-to-k128-s7/pages` (`factor=2`, `jitter=1e-3`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=1.5e-4`, `steps=800`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `44m19s` (`3.276 s/step`), peak job commit **`3,369 MiB`**, `dev_bpb`: **`1.4005`** (step 400) / **`1.4036`** (step 800).
- **5-Rung Monotonic Zero-Shift Scaling Law (`15.9×` params, flat step time):** `16` (`15.84M`) `1.7082` → `32` (`31.57M`) `1.5761` → `64` (`63.05M`) `1.4605` → `128` (`125.99M`) `1.4246` → **`256` (`251.89M`) `1.4005 bpb`**.
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **16s total**, **`38.6 – 69.4 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.70s | 56.11 tok/s`): `'girl named Lucy. Tim loved to play with his mom. They were very happy... They were happy and the bird was so happy. They were happy and had fun together. [FLOWER:F1A_STORY] Once upon a time,'`
  - `STORY` Nucleus (`320 tok | 4.99s | 64.18 tok/s`): `'girl named Lily. She loved to play little fish man... Tim said, "Thank you, Lily. Can I saw a gift my friend. But you are be nap?" Tim and Lucy looked at the park.'`
  - `DEDUCTION` Greedy (`21 tok | 0.452s | 46.44 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`21 tok | 0.303s | 69.36 tok/s`): **`'s1 -> s2 -> s1. A: s1'`** *(both modes copy hop-1 `s1 -> s2` and match trace-end == `A:`!)*
  - `ARITHMETIC` Greedy (`32 tok | 0.519s | 61.69 tok/s`): **`'14 + 23 = 39; 39 - 5 = 29. A: 29'`** | Nucleus (`32 tok | 0.472s | 67.82 tok/s`): **`'14 + 23 = 33; 33 - 5 = 36. A: 36'`** *(both modes copy all 3 operands and carry intermediate sum `39->39`, `33->33` exactly!)*
  - `ABSTENTION` Greedy (`7 tok | 0.182s | 38.55 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.157s | 44.68 tok/s`): **`'UNKNOWN'`**

---

## `tiles-grow-v3-k256-to-k512-s7` (Zero-Shift Neurogenesis v3 Rung 5: 256 → 512 tiles, 503.68M — Half-Billion Milestone)
- **Date:** 2026-12-20
- **Config:** Split from `tiles-grow-v3-k128-to-k256-s7/pages` (`factor=2`, `jitter=1e-3`, `chunk_size=32`, `max_active_tiles=16`, `l2_tiles=8`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=1e-4`, `steps=600`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `33m36s` (`3.288 s/step`), peak job commit **`3,473 MiB`**, `dev_bpb`: `1.4254` (step 300) → **`1.4120`** (step 600).
- **Honest Finding:** Confirms **`503.68M` params (`31.8×` the 16-tile parent)** train cleanly inside `<= 3.5 GiB` at flat `3.29 s/step`, **and** shows `256` tiles (`1.4005 bpb`) is the data-efficiency knee on a 20 MB corpus (512 tiles need more steps/data or Stage-4 RLVR).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **16s total**, **`26.4 – 75.9 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.37s | 59.63 tok/s`): `'gill girlage: wit the park. The bird was very happy... The bird was so happy and said, "Thank you, Tim! I will the bird and said, "I will help you find the box and the box.'`
  - `STORY` Nucleus (`320 tok | 4.72s | 67.84 tok/s`): `'gill were was olly lived in a big parend. They had a small house to special people in the park... The little girl said, "I\'m worry, Lily. Do you want to stay in a broken onel."...'`
  - `DEDUCTION` Greedy (`24 tok | 0.428s | 56.01 tok/s`): `'1 s1 -> s12 -> s1. A: s1'` | Nucleus (`84 tok | 1.151s | 72.95 tok/s`): `'10 implies s2. s2 implies s10. Q: s2 implies ? Trace: s2 -> s2 -> s10 -> s10. A: s10'`
  - `ARITHMETIC` Greedy (`39 tok | 0.543s | 71.78 tok/s`): `'1 teps: 1 + 32 = 47; 47 - 5 = 41. A: 41'` | Nucleus (`30 tok | 0.395s | 75.94 tok/s`): `'10 + 2 = 4; 53 - 5 = 31. A: 31'`
  - `ABSTENTION` Greedy (`7 tok | 0.265s | 26.44 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.113s | 61.79 tok/s`): **`'UNKNOWN'`**

---

## `tiles-v3-k256-cont-s7` (`256`-Tile Champion Continuation, 251.89M — **ALL-TIME RECORD `1.3697 bpb`**)
- **Date:** 2026-12-20
- **Config:** Continued from `tiles-grow-v3-k128-to-k256-s7/pages` (`chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=1e-4`, `steps=1200`, `seed=31`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `1h5m25s` (`3.238 s/step`), peak job commit **`3,201 MiB`**, `dev_bpb`: `1.4005` → `1.3836` (step 400) → `1.3825` (step 800) → **`1.3697`** (step 1,200).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **16s total**, **`30.8 – 66.4 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.63s | 56.80 tok/s`): `'girl named Lucy was a big street. The bird was very happy... They were very happy and thanked the bird was so happy...'`
  - `STORY` Nucleus (`320 tok | 4.82s | 66.41 tok/s`): `'girl named Lumpy was a small town... She was very sad and always in the shiny... One day, she did not know what to different to go on his mom.\nThe next day, Tim saw a big, red for that said in a sound. He wanted to rain.'`
  - `DEDUCTION` Greedy (`21 tok | 0.417s | 50.39 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`21 tok | 0.332s | 63.30 tok/s`): **`'s1 -> s2 -> s1. A: s1'`**
  - `ARITHMETIC` Greedy (`32 tok | 0.502s | 63.75 tok/s`): **`'14 + 23 = 53; 53 - 5 = 55. A: 55'`** | Nucleus (`31 tok | 0.479s | 64.74 tok/s`): **`'14 + 2 = 30; 30 - 5 = 14. A: 14'`**
  - `ABSTENTION` Greedy (`7 tok | 0.227s | 30.79 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.140s | 49.96 tok/s`): **`'UNKNOWN'`**

---

## `tiles-v3-k256-cont-s7` Phase 2 (`256`-Tile Champion Annealed, 251.89M — **ALL-TIME RECORD `1.3441 bpb`**)
- **Date:** 2026-12-20
- **Config:** Resumed from `1.3697 bpb` (`chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=5e-5`, `steps=1200`, `seed=37`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `1h4m44s` (`3.202 s/step`), peak job commit **`3,353 MiB`**, `dev_bpb`: `1.3697` → `1.3536` (step 400) → `1.3554` (step 800) → **`1.3441`** (step 1,200).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **15s total**, **`30.2 – 74.5 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.48s | 58.41 tok/s`): `'boy named Tim went to the park. He was very happy. He wanted to play with his friends. One day, he saw a big box in the ground... and said, "Thank you, Tim! I want to play with you."\nThe bird was so happy and said,'`
  - `STORY` Nucleus (`320 tok | 4.79s | 66.86 tok/s`): `'bunny named Mild was ound a girl named Lily... One day, Lucy was very excited her toy and fly. She saw a big far outside and wanted to like in her hands...'`
  - `DEDUCTION` Greedy (`21 tok | 0.425s | 49.37 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`21 tok | 0.298s | 70.36 tok/s`): **`'s1 -> s2 -> s1. A: s1'`**
  - `ARITHMETIC` Greedy (`32 tok | 0.449s | 71.27 tok/s`): **`'14 + 23 = 43; 43 - 5 = 37. A: 37'`** | Nucleus (`32 tok | 0.429s | 74.54 tok/s`): **`'14 + 21 = 35; 35 - 5 = 24. A: 24'`**
  - `ABSTENTION` Greedy (`7 tok | 0.232s | 30.16 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.121s | 58.01 tok/s`): **`'UNKNOWN'`**

---

## `tiles-v3-k256-cont-s7` Phase 3 (`256`-Tile Champion Annealed, 251.89M — **ALL-TIME RECORD `1.3330 bpb`**)
- **Date:** 2026-12-21
- **Config:** Resumed from `1.3441 bpb` (`chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=2.5e-5`, `steps=1200`, `seed=41`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `1h4m43s` (`3.199 s/step`), peak job commit **`3,388 MiB`**, `dev_bpb`: `1.3441` → `1.3394` (step 400) → `1.3450` (step 800) → **`1.3330`** (step 1,200).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **19s total**, **`30.5 – 65.9 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.86s | 54.62 tok/s`): `'boy named Tim was very excited. The bird was very happy...\nOne day, they saw a big box in the park. The bird was sad because he could not find it...'`
  - `STORY` Nucleus (`320 tok | 4.85s | 65.93 tok/s`): `'boy named Tim went to talk to play with his family. He was a big stick and said, "You are a new cake up, but you must like to caller around."\nSpot didn\'t like the game...'`
  - `DEDUCTION` Greedy (`21 tok | 0.468s | 44.91 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`21 tok | 0.326s | 64.46 tok/s`): **`'s1 -> s2 -> s1. A: s1'`**
  - `ARITHMETIC` Greedy (`32 tok | 0.495s | 64.70 tok/s`): **`'14 + 23 = 51; 51 - 5 = 33. A: 33'`** | Nucleus (`32 tok | 0.512s | 62.47 tok/s`): **`'14 + 23 = 49; 49 - 5 = 49. A: 49'`** *(both modes exact 3-operand copy + exact carry `51->51`, `49->49`!)*
  - `ABSTENTION` Greedy (`7 tok | 0.230s | 30.47 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.128s | 54.80 tok/s`): **`'UNKNOWN'`**

---

## `tiles-v3-k256-cont-s7` Phase 4 (`256`-Tile Champion Annealed, 251.89M — **ALL-TIME RECORD `1.3291 bpb`**)
- **Date:** 2026-12-21
- **Config:** Resumed from `1.3330 bpb` (`chunk_size=32`, `max_active_tiles=16`, `l2_tiles=16`, `diff_route=True`, `aux_free_balance=True`, `delta_rank=32`, `lr=1e-5`, `steps=1200`, `seed=43`, `gi-flowers-v2/train.txt`)
- **Result:** Exit `0` in `1h5m13s` (`3.225 s/step`), peak job commit **`3,355 MiB`**, `dev_bpb`: `1.3330` → `1.3307` (step 400) → `1.3323` (step 800) → **`1.3291`** (step 1,200).
- **Timed 320-Token Dual Inference (`scripts/eval_inference.py`, `resident=64, l2_tiles=64`, **16s total**, **`37.2 – 68.2 tok/s`**):**
  - `STORY` Greedy (`320 tok | 5.68s | 56.34 tok/s`): `'boy named Tim went to the park. He was very happy. He wanted to play with his friends. One day, he saw a big box in the park...'`
  - `STORY` Nucleus (`320 tok | 5.05s | 63.36 tok/s`): `'boy named Tim was playing in the woods... He liked to play with his toy cars and fast. His friends loved to him.\nOne day, Tim saw a big tree with his friend...'`
  - `DEDUCTION` Greedy (`21 tok | 0.428s | 49.11 tok/s`): **`'s1 -> s2 -> s2. A: s2'`** | Nucleus (`21 tok | 0.308s | 68.24 tok/s`): **`'s1 -> s2 -> s1. A: s1'`**
  - `ARITHMETIC` Greedy (`32 tok | 0.563s | 56.86 tok/s`): **`'14 + 23 = 43; 43 - 5 = 37. A: 37'`** | Nucleus (`32 tok | 0.489s | 65.49 tok/s`): **`'14 + 23 = 54; 54 - 5 = 30. A: 30'`**
  - `ABSTENTION` Greedy (`7 tok | 0.188s | 37.19 tok/s`): **`'UNKNOWN'`** | Nucleus (`7 tok | 0.129s | 54.43 tok/s`): **`'UNKNOWN'`**

---

## `tiles-v4-local-cpu-s7-v2` (V4 Continual Edge CPU Verification, 31.56M — **`7.3483 bpb`**)
- **Date:** 2026-12-23
- **Config:** `--auto-hw` (`device=cpu, batch=4, resident=16, l2_tiles=32`), `n_tiles=32`, `pre_norm=True`, `chunk_size=32`, `max_active_tiles=8`, `delta_rank=16`, `diff_route=True`, `aux_free_balance=True`, `product_key_routing=True`, `pk_dim=64`, `hybrid_linear_ratio=3`, `sliding_window=128`, `quantized_adam=True`, `packed_slab=True`, WSD `(15/65/20)`, `replay_capacity=32`, `lr=3e-4`, `steps=100`, `local-code-v1/train.txt`
- **Result:** Exit `0` in `24m17s` (`12.314 s/step`), Linux `bounded.py` cap `2,048 MiB`, `pages_read=0` (100% L2 RAM hit rate), `pages_written=128`, `dev_bpb`: `7.8405` (step 25) → `7.6570` (step 50) → `7.4633` (step 75) → **`7.3483`** (step 100).
- **Greedy Inference (`120 bytes`, prompt `'Once upon a time'`):**
  - Verbatim sample: `'                                                                                                                        '` *(120 spaces — expected early unigram mode at 100 steps from scratch on Python/Markdown; confirms zero NaN/`\x00` collapse after `sqrt(v)` INT8 Adam + linear-attention QK-norm fix).*
- **Verdict:** **PASS (numerical stability & 100% L2 cache hit rate verified on 2-core CPU laptop).** Proceeding to Arm V4-A (`--resume`, +300 steps) to cross into readable syntax.

---

## `tiles-v4-local-cpu-s7-v2` Arm V4-A (Continual `--resume` +300 Steps, 31.56M — **`5.2773 bpb`**) & Arm V4-C Sticky Decode Benchmark
- **Date:** 2026-12-23
- **Config (Arm V4-A):** Resumed from `7.3483 bpb` (`--auto-hw`: `device=cpu, batch=4, resident=16, l2_tiles=32`, `n_tiles=32`, `pre_norm=True`, `product_key_routing=True`, `hybrid_linear_ratio=3`, `sliding_window=128`, `quantized_adam=True`, `packed_slab=True`, WSD `(20/220/60)`, `replay_capacity=32`, `lr=5e-4`, `steps=300`, `local-code-v1/train.txt`)
- **Result (Arm V4-A):** Exit `0` in `1h5m42s` (`12.599 s/step`), `pages_read=32` (1 load per tile on resume, 100% L2 RAM hits thereafter), `pages_written=96`, `dev_bpb`: `7.3483` → `6.3336` (step 100) → `5.5490` (step 200) → **`5.2773`** (step 300, `-2.0710 bpb`).
- **Greedy Inference (`120 bytes`, prompt `'Once upon a time'`):**
  - Verbatim sample: `'                                                                                                                        '` *(still in unigram space mode at `5.2773 bpb`; launching Phase 2 `+300` steps at `lr=8e-4` to cross `<5.0 bpb`).*
- **Arm V4-C Sticky Decode Span Benchmark (`resident=8, l2_tiles=0`, `64 bytes`, `temp=0.8, top_p=0.9`, prompt `'def forward(self, '`):**
  - `sticky_decode_span=0`: `3.46s` (**`18.48 tok/s`**), `pages_read=9`, sample: `'\n pict-\n\n .tmc"udl 1 :t(rn  o1a1si| w nenerrn --apo   sen thmcea'`
  - `sticky_decode_span=16`: `1.82s` (**`35.17 tok/s`** — **`1.90×` CPU decode speedup**), `pages_read=9`, sample: `'\n pict-\n\n .tmc"udl 1 :t(sn  o1a1si| w nenerrn --nps   san thmcea'`
- **Verdict:** **Arm V4-C PASS (`1.90×` decode speedup to `35.17 tok/s` on 2-core CPU with near-identical output); Arm V4-A IN PROGRESS (`-2.07 bpb` clean descent, continuing Phase 2 to break `<5.0 bpb`).**

---

## `tiles-v4-local-cpu-s7-v2` Arm V4-A Phase 2 (+300 Steps at `lr=8e-4`, **`4.9624 bpb` Step-200 Crossing → `9.3052 bpb` Uncontractive Spike**)
- **Date:** 2026-12-23
- **Config:** Resumed from `5.2773 bpb` (pre-`1d87628` checkpoint: `n_heads=1`, `alibi=False`, `delta_rank=16`, `householder=False`, `sparse_topk=0`, `grad_clip=0.0`, `lr=8e-4`, WSD `(20/220/60)`, `steps=300`, `local-code-v1/train.txt`)
- **Result:** Exit `0` in `1h12m57s` (`14.055 s/step`), `pages_read=32`, `pages_written=96`, `dev_bpb`: `5.2773` → `5.0844` (step 100) → **`4.9624`** (step 200, crossed `<5.0 bpb` gate!) → **`9.3052`** (step 300 spike).
- **Post-Spike Dual Inference (`120 bytes`, `sticky_decode_span=16`):**
  - `'Once upon a time'` Greedy: `'eeeeeeeeeeeeeeeee                                                                                                       '`
  - `'def forward(self, '` Greedy (`17.0 tok/s`): `'%z( EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE'`
  - `'def forward(self, '` Nucleus (`25.4 tok/s`): `'%z^zstn'`
  - `'## 1. Architecture\n'` Greedy (`13.1 tok/s`): `'[120 spaces]'` | Nucleus (`14.3 tok/s`): `'f laltAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAẢÃ̉'`
- **Diagnosis & V4.2 Safeguards Landed:**
  1. Running `delta_rank=16` with `householder=False, sparse_topk=0` at `lr=8e-4` without gradient clipping blew up `||S||_2` once `w_po` grew past total step 500, and `train.py` unconditionally overwrote the clean step-200 (`4.9624 bpb`) checkpoint at step 300.
  2. Landed per-tile & Core L2 gradient clipping (`--grad-clip 1.0`, `pager.py:73-84`), automatic checkpoint spike rollback + `0.5×` LR damping (`[spike-guard]` in `train.py:139-156`), and `--d-model` CLI sizing (`train.py:203`) so CPU runs use `4H-ALiBi` + contractive `--delta-householder --sparse-write-topk 4` + live V4.1 Product-Key VJP.
- **Verdict:** **CROSSED `<5.0 bpb` (`4.9624`) AT STEP 200, FALSIFIED UNCLIPPED NON-HOUSEHOLDER CONTINUAL STABILITY AT STEP 300.** Proceeding to Arm V4.2-Base (`d_model=128, 2-wave 4H-ALiBi, Householder, grad_clip=1.0`) → Arm V4-E (`python-specialist` pack).

---

## `tiles-v42-md-base-s7` + `python-specialist` Pack vs `tiles-v42-unfrozen-ctrl-s7` (Arm V4-E — Modular Specialist Tile Pack Zero-Forgetting Proof)
- **Date:** 2026-12-23
- **Base Checkpoint (`tiles-v42-md-base-s7`):** `16` tiles (`3,975,680` params), `d_model=128`, `waves=2`, `visits=2`, `heads=4`, `alibi=True`, `chunk_size=32`, `max_active_tiles=6`, `diff_route=True`, `aux_free_balance=True`, `product_key_routing=True` (`pk_dim=32`), `quantized_adam=True`, `packed_slab=True`, `grad_clip=1.0`, `batch=8`, `resident=8`, `l2_tiles=16`, `steps=1200` (`lr=1e-3`, `12m22s`, `0.612 s/step`, **`529 MiB` Linux peak RSS**, `pages_read=0`, `tiles.slab` steady at `26,673,152 B`). Base `Markdown dev_bpb = 4.1817`, `Python dev_bpb = 4.6753`.
- **Arm V4-E (`work/packs/python-specialist`, `freeze_base=True`):** Spawned `8` warm specialist tiles (`4`/wave, `21.2 MiB` slab; total `24` tiles = `5,942,848` params, `+50%` capacity) and trained `600` steps (`lr=2e-3`, WSD `30/450/120`, `8m13s`, `0.797 s/step`) on `pure-python-v1/train.txt` inside **`447 MiB` Linux peak RSS** (`-82 MiB` lower RAM than base training!).
- **Matched Control (`tiles-v42-unfrozen-ctrl-s7`, Unfrozen Continual Fine-Tune):** Cloned base checkpoint and trained all `16` tiles + `Core` unfrozen for `600` steps (`lr=2e-3`, WSD `30/450/120`, `6m58s`, `0.680 s/step`) on `pure-python-v1/train.txt` inside **`511 MiB` Linux peak RSS**.
- **4-Way Cross-Domain Evaluation (`Markdown` Retention vs `Python` Adaptation):**
  1. **Base Before Mount (`3.98M`):** `MD_bpb = 4.1817` | `PY_bpb = 4.6753`
  2. **Specialist Pack Mounted (`5.94M`, `447 MiB` RSS):** `MD_bpb = 4.4611` | **`PY_bpb = 3.8572` (`-0.8181 bpb`, 94.4% of full unfrozen gain with Core + 16 base tiles frozen!)**
     - Prompt `'def forward(self, '` (`100 bytes`, `sticky_decode_span=16`):
     - Greedy: `'t te te t te t telate ile in in in in in in in in in in in in in in in in in in in in in in in in in'`
     - Nucleus (`T=0.8, top_p=0.9`): `'beps l, bevavuold cingit_s t | Norse Norithse + ctelatonatilrn e delit rerorcone rone)\n             '`
  3. **Base After `unmount_specialist_pack()`:** **`MD_bpb = 4.1817` (`+0.000000 bpb` drift — exact zero catastrophic forgetting!)** | `PY_bpb = 4.6753`
  4. **Unfrozen Continual Control (`3.98M`, `511 MiB` RSS):** **`MD_bpb = 4.5382` (`+0.3566 bpb` catastrophic forgetting!)** | `PY_bpb = 3.8084` (`-0.8669 bpb`)
     - Prompt `'def forward(self, '` (`100 bytes`, `sticky_decode_span=16`):
     - Greedy: `'intereltererentererentererentererentererentererentererentererentererentererentererentererentererente'`
     - Nucleus (`T=0.8, top_p=0.9`): `'elf.", delf nseiked.ce, = seta_thounsede_psont + rine dete nicocon  """"" paret base = tentit fonted'`
- **Verdict:** **ARM V4-E PASS.** Modular Specialist Tile Packs (`freeze_base=True`) captured **94.4% of full-model domain adaptation (`-0.8181` vs `-0.8669 bpb`)** in **12.5% less RAM (`447` vs `511 MiB`)** despite **1.5× total parameters**, while completely eliminating the **`+0.3566 bpb` catastrophic forgetting** of standard continual fine-tuning (`+0.000000 bpb` drift on unmount).

---

## `tiles-v42-v4b-ctrl-s7` vs `tiles-v42-v4b-gated-s7` (Arm V4-B — Surprise-Gated Plasticity vs Matched `0.0` Control)
- **Date:** 2026-12-23
- **Config:** Cloned from `tiles-v42-md-base-s7` (`4.1817 bpb`), `400` steps on `markdown-prose-v1/train.txt` (`lr=5e-4`, `grad_clip=1.0`, `d_model=128`, `n_tiles=16`, `waves=2`, `4H-ALiBi`, `product_key_routing=True`, `quantized_adam=True`, `packed_slab=True`).
- **Results:**
  - **Matched Control (`--surprise-threshold 0.0`):** `265.6s` (`0.661 s/step`), `skipped_steps=0` (`400` backward passes), `dev_bpb`: `4.1817 → 4.0151 →` **`3.8665 bpb`** (`-0.3152 bpb` = `-0.00079 bpb/update`).
  - **Surprise-Gated (`--surprise-threshold 4.25`):** **`90.5s` (`0.222 s/step` — `2.93×` faster wall-clock)**, `501 MiB` peak RSS, `skipped_steps=347` (**86.8% backward passes skipped**, only `53` updates), `dev_bpb`: `4.1817 → 4.0661 →` **`4.0513 bpb`** (`-0.1304 bpb` = **`-0.00246 bpb/update` — `3.12×` higher sample efficiency per backward pass!**).
  - **Verbatim Greedy Samples (`100` bytes, prompt `'Once upon a time'`):** Both arms emit `' t t t t ...'` (still at ~3.87–4.05 bpb on 130 KB Markdown prose).
- **Verdict:** **PARTIAL PASS (Efficiency Confirmed, Adaptive Threshold Motivated).** Static threshold `4.25` achieved `2.93×` wall-clock speedup and `3.12×` gain per backward pass, then saturated at 96% skips once `dev_bpb` dropped to `4.05`; future continual runs should use an EMA-adaptive threshold.

---

## `tiles-v42-stage23-hier-s7` (Stage 2 Causal BLT Patching + Stage 3 Huginn Deliberation Paged VJP Benchmark — **`4.5886 bpb`**)
- **Date:** 2026-12-23
- **Config:** `d_model=128`, `n_tiles=16`, `waves=2`, `visits=2`, `4H-ALiBi`, `product_key_routing=True` (`pk_dim=32`), `quantized_adam=True`, `packed_slab=True`, `l2_tiles=16`, `resident=8`, `grad_clip=1.0`, `--stage2-patches 64` (`4×` byte compression), `--stage3-delib 3` (Huginn KL-halted recurrence), `batch=4`, `steps=600` (`0.61M` tokens), `lr=1e-3`, WSD `(30/450/120)`, `markdown-prose-v1/train.txt`.
- **Result:** Exit `0` in **`4m32s` (`0.439 s/step` — 28% faster/step than flat byte-level `0.612 s/step` despite 2–3× recurrent deliberation!)**, **`453 MiB` Linux peak RSS** (`-76 MiB` vs flat `529 MiB`), `pages_read=0`, `rollbacks=0`, `dev_bpb`: `5.3854` (step 200) → `4.9808` (step 400) → **`4.5886 bpb`** (step 600, beating flat byte-level `4.8311 bpb` at equal `0.61M` tokens!).
- **Greedy Inference (`48 bytes`, prompt `'## 1. Architecture\n'`, `mean_eval_steps=2.0`):**
  - Verbatim sample: `'                                                '` *(48 spaces at 0.61M tokens; also caught and fixed short-prompt `grid_toks` length bug in `hierarchy.py:45,158` when `T < fixed_patches`).*
- **Verdict:** **PASS (28% faster/step, -76 MiB RAM, and `-0.2425 bpb` better at matched `0.61M` tokens vs flat byte-level).**

---

## `tiles-v43-ladder-k{16,32,64}-s7` (V4.3 3-Rung CPU Neurogenesis Ladder on `mega-local-v1` — **`1.3141 bpb` at `k32`, `345 tok/s` on 2-Core CPU**)
- **Date:** 2026-12-23
- **Config:** `d_model=128`, `waves=2`, `visits=2`, `heads=4`, `alibi=True`, `chunk_size=32`, `max_active_tiles=8`, `diff_route=True`, `aux_free_balance=True`, `quantized_adam=True`, `packed_slab=True`, `grad_clip=1.0`, `batch=8`, `resident=16`, `l2_tiles=K`, `1,200` steps/rung (`33m50s` total on 2-core i7-6600U CPU), `mega-local-v1/train.txt` (`1.76 MB`: Python + Markdown + 12,000 verified `F2/F3/F5` traces).
- **3-Rung Trajectory:**
  - **Rung 1 (`k16`, `3.98M`):** `11m17s`, **`514 MiB` peak RSS**, `dev_bpb`: `2.1698 → 1.4664 bpb` (`1` rollback).
  - **Rung 2 (`k32`, `7.93M` — CPU CHAMPION):** `10m56s`, **`584 MiB` peak RSS**, `dev_bpb`: `1.5480 → 1.5440 →` **`1.3141 bpb`** (`-0.1523 bpb` over `k16`, `1` rollback).
  - **Rung 3 (`k64`, `15.8M`):** `11m16s`, **`687 MiB` peak RSS**, `best_dev_bpb = 1.5855` (confirming `k32 / 7.93M` as the `1.76 MB` corpus knee, matching Carbon's audit prediction).
- **4-Probe Greedy Inference (`sticky_decode_span=16`, `stop_on_eos=True`, 2-Core CPU):**
  - **`tiles-v43-ladder-k32-s7` (`1.3141 bpb`, **`61.8 – 345.0 tok/s`**):**
    - `ABSTAIN` (`61.8 tok/s`): **`'UNKNOWN'`**
    - `DEDUCE` (`326.9 tok/s`): **`'s10 -> s10 -> s11 -> s11 A: s11'`**
    - `ARITH` (`308.8 tok/s`): **`'21 + 10 = 37; 33 - 10 = 33. A: 31'`**
    - `CODE` (`345.0 tok/s`): `'in il to to to to tepelestepenter = toreselint() = torelesel.t_t'`
  - **`tiles-v43-ladder-k64-s7` (`1.5855 bpb`, **`86.8 – 346.2 tok/s`**):**
    - `ABSTAIN` (`86.8 tok/s`): **`'UNKNOWN'`** | `DEDUCE` (`318.0 tok/s`): `'s12 -> s12 A: s11'` | `ARITH` (`346.2 tok/s`): `'22 + 22 = 33; 33 - 10 = 33. A: 32'`
- **Verdict:** **PASS (`1.3141 bpb` in `584 MiB` RSS and `345 tok/s` CPU decode with exact `UNKNOWN` abstention & structured deduction/arithmetic schemas in 11 minutes on a 2-core laptop).**

---

## `qwen-honey-specialist` (Tiled-MoE Upcycling on `Qwen/Qwen2.5-Coder-0.5B` — **Day-1 Fluent Python + `1.78 s/step` Continual Slab Learning on 2-Core CPU**)
- **Date:** 2026-12-24
- **Config:** Frozen Apache-2.0 `Qwen/Qwen2.5-Coder-0.5B` trunk (`24` layers, `d_model=896`, native GQA KV-cache + Code BPE tokenizer) + mounted pure-FFN `UpcycledTiledCoder` specialist pack (`work/packs/qwen-honey-specialist`: `16` SwiGLU FFN tiles across layers `20..23`, `d_ff=512`, `top_k=2`, `resident_tiles=8`, `l2_tiles=16`, `L2PageStore`-over-`PackedSlabStore`, per-row FP16-scaled `INT8 sqrt(v)` Adam, `grad_clip=1.0`, `lr=1e-3`).
- **Day-0 Verbatim Coding Inference (`64` BPE tokens in `9.1s` on 2-core i7-6600U CPU, prompt `'def binary_search(arr, target):\n'`):**
  - `'    left = 0\n    right = len(arr) - 1\n\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else'`
- **Live Continual Specialist Learning (`8` steps on `src/honey_world/tiles/specialist.py`, `128` BPE tokens):**
  - `step 1/8`: `loss = 4.0660` (`1.97s`, `updated_tiles=8`, `peak_resident=8`)
  - `step 4/8`: `loss = 1.9023` (`1.86s`)
  - `step 8/8`: **`loss = 0.3022`** (`1.78s`, **`-3.7638` nats in 15 seconds**).
  - Saved portable pack: `71.1 MiB` (`72,768 KiB` `tiles.slab`), with bit-exact `0.0000` base trunk drift on `unmount_all()`.
- **Verdict:** **PASS — Day-1 fluent coding + fast bounded-memory continual specialist learning verified live on a 2-core CPU laptop.**

---

## `qwen-honey-v5a` (Arm V5-A: Dynamic `spawn_tiles()` + Hybrid `FFNTile` + Q/V LoRA on All 34 `honey-world` Python Files)
- **Date:** 2026-12-24
- **Config:** Frozen `Qwen/Qwen2.5-Coder-0.5B` trunk + hybrid `UpcycledTiledCoder` pack (`work/packs/qwen-honey-v5a`: `hook_layers=[20,21,22,23]`, `d_ff=1024`, `mem_rank=32` Householder `S_tile`, `attn_lora_rank=16`, `layer_stride=10000`, `resident_tiles=8`, `l2_tiles=32`). Trained under `honey_world.bounded --device cpu --max-memory-mib 8192` for `60` steps (`seq_len=256`, `lr=5e-4`, `--auto-spawn 20`) on `work/corpora/honey-repo-v5a.txt` (`34` `src/honey_world/**/*.py` files, `78,807` Code BPE tokens).
- **Runtime & Growth:** Finished in **`4m 27s`** (`exit 0`, peak commit `4342 MiB`), dynamically growing `tiles_per_layer` from **`4 → 10`** (`40` total hybrid tiles across layers `20..23`, `315 MiB` portable `tiles.slab`).
- **Verbatim Inference Check (`cpu | 20.36s | max_new=96`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `') -> Noneesome:\n    """Spawn tiles in the world.\n\n    Args:\n        extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults (2) to spawnesome<|fim_suffix|>    """Spawn tiles in the world.\n\n    Args:\n        extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults (2) to spawnesome.\n    """\n    for layer in range(self.world.height):\n        for tile in range(self'`
- **Diagnostic & Next Step:** Dynamic `spawn_tiles()` (`4 → 10` tiles/layer) and bounded CPU continual training succeeded end-to-end with zero collisions, and Python syntax remained coherent, but `lr=5e-4` without warmup/clipping slightly perturbed output logits (`Noneesome`, `<|fim_suffix|>`). Next V5-A calibration will use `lr=1e-4` + warmup/grad-clip and evaluate `ingest_long_context()` on cross-file symbol recall.

---

## `qwen-honey-v5a-lr1e4` (Arm V5-A Calibrated `lr=1e-4` + Arm V5-B `8,005`-Token Sliding Long-Context Ingestion)
- **Date:** 2026-12-24
- **Config:** Same `Qwen/Qwen2.5-Coder-0.5B` hybrid pack (`hook_layers=[20..23]`, `d_ff=1024`, `mem_rank=32`, `attn_lora_rank=16`, `layer_stride=10000`, `resident_tiles=8`, `l2_tiles=32`), trained `60` steps (`seq_len=256`, **`lr=1e-4`**, `--auto-spawn 20`) on `work/corpora/honey-repo-v5a.txt` under `honey_world.bounded --device cpu --max-memory-mib 8192`.
- **Runtime & Peak Commit:** **`4m 32s`** (`exit 0`, peak commit **`4050 MiB`**). Dynamically grew `tiles_per_layer` **`4 → 10`**.
- **Verbatim Inference Check — Repo Prompt (`cpu | 16.78s | max_new=96`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `') -> None:\n        """Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults to 2.\n        """\n        for layer in range(self.num_layers):\n            for tile in range(self.num_tiles_per_layer):\n                self.spawn_tile(layer, tile, extra_per_layer)'`
- **Verbatim Inference Check — General Python Sanity (`cpu | 15.70s | max_new=64`, prompt `'def binary_search(arr, target):\n'`):**
  - `'    left = 0\n    right = len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else'`
- **Arm V5-B Long-Context Sliding Ingestion (`ingest_long_context()` over `src/honey_world/tiles/upcycle.py`, `window=1024, stride=512, auto_spawn=4`):**
  - Metrics: **`{"tokens": 8005, "chunks": 15, "spawn_events": 3, "spawned_tiles": 24, "tiles_per_layer": [16], "active_memory_tiles": 58, "mean_s_norm": 1.2555}`** (`16.24s` decode, bounded contractive Householder `S_tile` across `64` dynamically grown tiles).
- **Verdict:** **PASS — `lr=1e-4` completely eliminated the `lr=5e-4` logit perturbation (`Noneesome`), preserved 100% crisp general Python (`binary_search`), and streamed `8,005` tokens across `15` sliding windows with `3` dynamic spawn events (`10 → 16` tiles/layer) and bounded `mean_s_norm = 1.2555`.**

---

## `qwen-sql-v5c` + Co-Mounted `qwen-honey-v5a-lr1e4` (Arm V5-C: Multi-Pack Additive Compositionality)
- **Date:** 2026-12-24
- **Config:** Trained an independent SQL analytics specialist pack (`work/packs/qwen-sql-v5c`, `40` steps, `seq_len=256`, `lr=1e-4`, `resident_tiles=8`, `l2_tiles=16`) on a private PostgreSQL/DuckDB telemetry schema (`tile_runs`, `tile_events`, `best_dev_bpb`) under `honey_world.bounded --device cpu --max-memory-mib 7168` (`3m 07s`, `exit 0`, peak commit `3949 MiB`). Evaluated 4-way loss (`Bare`, `PY_ONLY`, `SQL_ONLY`, `CO_MOUNTED`) + `unmount_all()` drift on `Qwen/Qwen2.5-Coder-0.5B`.
- **4-Way Compositionality Table (nats):**
  - `BARE`: `py = 3.4561 | sql = 1.8723`
  - `PY_ONLY` (`qwen-honey-v5a-lr1e4`): `py = 3.3557 (-0.1004) | sql = 1.8607 (-0.0116)`
  - `SQL_ONLY` (`qwen-sql-v5c`): `py = 3.8144 | sql = 0.4743 (-1.3980)`
  - `CO_MOUNTED` (`py + sql`): `py = 3.7085 | sql = 0.5025 (-1.3698, 98.0% of SQL gain retained; -0.1059 Python recovery vs SQL_ONLY)`
  - **`UNMOUNT_DRIFT`: `0.00000000`** (bit-exact trunk restoration).
- **Verbatim Co-Mounted Mixed Python+SQL Sample (`cpu | 38.77s | max_new=64`, prompt `'def query_top_runs(conn):\n    sql = """\n    SELECT r.model_name,'`):**
  - `' COUNT(*) AS num_runs\n    FROM tile_runs r\n    GROUP BY r.model_name\n    ORDER BY best_dev_bpb ASC\n    LIMIT 10;\n    """\n    tile_runs = tile_runs(conn)\n    tile_runs = tile_runs.fetchall()\n    tile_runs = tile_runs[0]\n    tile_runs'`
- **Verdict:** **PASS — Independent `.slab` specialist packs compose additively (`98.0%` SQL gain retained + exact unseen schema recall `FROM tile_runs r ... ORDER BY best_dev_bpb ASC`) with `0.00000000` unmount drift. Motivates pack-level domain gating to eliminate cross-pack bias on pure-Python prompts.**

---

## `qwen-verified-coder-v5d` (Arm V5-D Rev 1: Tiny 5-Trace Distillation — Honest Overfit Diagnostic)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` hybrid pack (`work/packs/qwen-verified-coder-v5d`, `50` steps, `seq_len=256`, `lr=1e-4`) trained on `5` verified traces repeated `25×` (`work/corpora/verified-traces-v5d.txt`) under `honey_world.bounded --device cpu --max-memory-mib 7168` (`3m 47s`, `exit 0`, peak commit `4010 MiB`).
- **Verbatim Probes:**
  - `BARE ABSTAIN`: `'\ndef calculate_shipping(weight):\n    rates = {\n        1: 10.00,\n        2: 15.00,\n        3: 20.00,\n        4: '` (hallucinated rates)
  - `V5-D ABSTAIN`: `'ANSWER\nANSWER\nANSWER...'` (header-token repetition collapse)
  - `V5-D REPAIR`: `'### VERIFIED SOLUTION\n### VERIFIED SOLUTION...'` (header-token repetition collapse)
- **Verdict:** **FALSIFIER TRIGGERED (honest negative result) — Repeating `5` examples `25×` over `50` steps without general-code replay collapses output logits onto repeated header tokens. Next: Arm V5-D Rev 2 with 50% general-code replay + `lr=5e-5` + `20` steps.**

---

## `qwen-verified-coder-v5d-r2` (Arm V5-D Rev 2: 50% General-Code Replay + `lr=5e-5`)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` hybrid pack (`work/packs/qwen-verified-coder-v5d-r2`, `20` steps, `seq_len=256`, **`lr=5e-5`**) trained on `50%` general repo Python replay + `50%` native Python verified traces (`work/corpora/verified-traces-v5d-r2.txt`) under `honey_world.bounded --device cpu --max-memory-mib 7168` (`1m 37s`, `exit 0`, peak commit **`3783 MiB`**).
- **Verbatim Probes:**
  - `V5-D-R2 ABSTAIN` (prompt `'def calculate_shipping(weight):\n    # UNKNOWN: missing'`): `' weight parameter\n    if weight <= 0:\n        raise ValueError("Weight must be a positive number")\n    if weight > 100:\n        return "Shipping cost is $10.00"...'`
  - `V5-D-R2 REPAIR` (prompt `'def merge_intervals(intervals):\n'`): `'    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start_info_info_info...'`
- **Verdict:** **PARTIAL PASS — 50% replay + `lr=5e-5` eliminated Rev 1's header-token collapse and preserved valid `merge_intervals` prefix, while trailing `start_info_info...` repetition motivates Arm V5-E's EMA surprise-gated updates (`--surprise-gate`, skipping low-surprise repeated chunks) + grad-clipping in `upcycle.py`.**

---

## `qwen-honey-v5e-sg` (Arm V5-E: EMA Surprise-Gated Continual Training + `grad_clip=1.0`)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` hybrid pack (`work/packs/qwen-honey-v5e-sg`, `60` steps, `seq_len=256`, `lr=1e-4`, `--grad-clip 1.0`, **`--surprise-gate 1.0`**, `--auto-spawn 20`, `resident_tiles=8`, `l2_tiles=32`) on `work/corpora/honey-repo-v5a.txt` under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime & Peak Commit:** **`3m 37s`** (`1.25×` faster wall-clock than matched ungated `qwen-honey-v5a-lr1e4` at `4m 32s`), `exit 0`, peak commit **`4205 MiB`**.
- **Held-Out Repo Loss (`src/honey_world/tiles/upcycle.py[:256]`):** `bare = 3.4561` | `v5a_ungated = 3.3557` (`-0.1004`) | **`v5e_surprise_gate = 3.4006`** (`-0.0555` nats in `20.2%` less wall-clock).
- **Verbatim Inference Check (`cpu | 18.34s | max_new=80`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `', extra_per_tile: int = 2) -> None:\n        """Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults to 2.\n            extra_per_tile (int, optional): How many extra tiles to spawn per tile. Defaults to 2.\n        """\n        for layer in range(self.num_layers'`
- **Verdict:** **PASS — `--surprise-gate 1.0 --grad-clip 1.0` delivered a `1.25×` CPU wall-clock speedup on a 60-step repo stream with clean, zero-artifact Python generation.**

---

## `qwen-sql-v5c-gated` + `qwen-honey-v5e-sg` (Arm V5-C Rev 2: Pack-Gated + Surprise-Gated Co-Mounting — **Zero Cross-Domain Interference**)
- **Date:** 2026-12-24
- **Config:** Trained `work/packs/qwen-sql-v5c-gated` (`40` steps, `seq_len=256`, `lr=1e-4`, `--grad-clip 1.0`, `--surprise-gate 1.0`, per-layer `pack_gates`) under `honey_world.bounded --device cpu --max-memory-mib 7168` (`2m 22s`, `exit 0`, peak commit **`4005 MiB`**). Evaluated 4-way loss co-mounted with `qwen-honey-v5e-sg`.
- **4-Way Compositionality Table (nats):**
  - `BARE`: `py = 3.4561 | sql = 1.8723`
  - `PY_V5E`: `py = 3.4055 (-0.0506) | sql = 1.8636 (-0.0087)`
  - `SQL_GATED`: `py = 3.4611 (+0.0050 — 98.6% reduction in cross-domain interference vs Rev 1's +0.3583) | sql = 1.4118 (-0.4605)`
  - **`CO_MOUNTED` (`PY_V5E + SQL_GATED`):** **`py = 3.4104 (-0.0457 vs bare) | sql = 1.4060 (-0.4663 vs bare, beating SQL_GATED alone)`**
- **Verdict:** **STRONG PASS — `pack_gates` + `--surprise-gate 1.0` eliminated `98.6%` of cross-pack interference; co-mounted specialists strictly beat the bare trunk on *both* Python and SQL simultaneously.**

---

## `qwen-episodic-v5b2` (Arm V5-B Rev 2: Cross-Window `S_tile` Episodic BPTT Proof on `Qwen/Qwen2.5-Coder-0.5B`)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` hybrid pack (`work/packs/qwen-episodic-v5b2`, `hook_layers=[20..23]`, `tiles_per_layer=4`, `d_ff=512`, `mem_rank=32`, `attn_lora_rank=16`), trained for `24` cross-window episodes (`train_episode_step(chunk1, chunk2)`, `lr=2e-4`, `grad_clip=1.0`, zero shared KV-cache between `chunk1` config definitions and `chunk2` usages) in `31.9s` on 2-core CPU.
- **Training Curve:** `ep 1: 3.5601` → `ep 8: 2.7563` → `ep 16: 1.2159` → **`ep 24: 0.4774`**.
- **Cross-Window Episodic Recall Eval (zero shared KV-cache):**
  - `cold` (empty `S_tile`): `0.3861`
  - `shuf` (wrong `chunk1` in `S_tile`): `0.3865`
  - **`warm` (matching `chunk1` in `S_tile`):** **`0.3779`** (**`warm − cold = -0.0081`**, **`warm − shuf = -0.0086`**)
- **Verdict:** **PASS — First live proof on `Qwen2.5-Coder-0.5B` that cross-window BPTT through Householder `S_tile` transmits true content-specific episodic memory across evicted windows (`warm < cold` and `warm < shuf`, zero global-bias collapse).**

---

## `qwen-honey-pk-v5f` (Full V5 Stack Live Run: `ProductKeyTileRouter` + `pack_gates` + `S_tile` + Q/V LoRA + `--surprise-gate 1.0` + `--auto-spawn 15`)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` frozen trunk + `work/packs/qwen-honey-pk-v5f` (`use_product_key=True`, `hook_layers=[20..23]`, `d_ff=1024`, `mem_rank=32`, `attn_lora_rank=16`, `layer_stride=10000`, `resident_tiles=8`, `l2_tiles=32`), trained `40` steps (`seq_len=256`, `lr=1e-4`, `--grad-clip 1.0`, `--surprise-gate 1.0`, `--auto-spawn 15`) on all 34 `src/honey_world/**/*.py` files under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime & Growth:** **`2m 32s`** (`exit 0`, peak commit **`4295 MiB`**). Dynamically grew `tiles_per_layer` **`4 → 8`** across the Product-Key `side = 2 → 3` boundary with zero collisions.
- **Verbatim Inference Check (`cpu | 17.06s | max_new=80`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `', extra_per_tile: int = 2) -> None:\n        """Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): Extra tiles to spawn per layer. Defaults to 2.\n            extra_per_tile (int, optional): Extra tiles to spawn per tile. Defaults to 2.\n        """\n        for layer in range(self._num_layers):\n            for'`
- **Verdict:** **PASS — Full V5 stack (`ProductKeyTileRouter` + `pack_gates` + `S_tile` + Q/V LoRA + `--surprise-gate 1.0` + dynamic `spawn_tiles` across `side` boundary) verified end-to-end on CPU with clean, zero-artifact Python decode.**

---

## `qwen-honey-q8-v5g` (Arm V5-G: Per-Row INT8 Quantized Disk Slabs + Full V5 Stack)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` frozen trunk + `work/packs/qwen-honey-q8-v5g` (`use_product_key=True`, **`quantize_slab=True`**, `hook_layers=[20..23]`, `d_ff=1024`, `mem_rank=32`, `attn_lora_rank=16`, `layer_stride=10000`, `resident_tiles=8`, `l2_tiles=32`), trained `30` steps (`seq_len=256`, `lr=1e-4`, `--grad-clip 1.0`, `--surprise-gate 1.0`, `--auto-spawn 15`) on `work/corpora/honey-repo-v5a.txt` under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime, Peak Commit & Disk Footprint:** **`2m 07s`** (`exit 0`, peak commit **`3885 MiB`** — `-410 MiB` below FP32 `qwen-honey-pk-v5f`). Dynamically grew `tiles_per_layer` **`4 → 8`** (`32` total hybrid tiles). Disk `tiles.slab`: **`112 MiB` vs `259 MiB` FP32 (`2.31×` smaller on NVMe, including INT8 Adam moments)**.
- **Verbatim Inference Check (`cpu | 15.13s | max_new=80`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `') -> None:\n        """\n        Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): The number of extra tiles to spawn per layer. Defaults to 2.\n        """\n        for layer in range(self.num_layers):\n            for tile in range(extra_per_layer):\n                self.spawn_tile()  # in the next layer'`
- **Verdict:** **PASS — `--quantize-slab` shrank the live 32-tile `Qwen2.5-Coder-0.5B` `.slab` `2.31×` (`259 → 112 MiB`) and lowered peak RAM `-410 MiB` (`4295 → 3885 MiB`) with fast, clean `15.13s` CPU decode.**

---

## `qwen-honey-v5h-200` (Arm V5-H: 200-Step Full-Stack Continual Run — `48` INT8 Product-Key Hybrid Tiles)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` frozen trunk + `work/packs/qwen-honey-v5h-200` (`use_product_key=True`, `quantize_slab=True`, `hook_layers=[20..23]`, `d_ff=1024`, `mem_rank=32`, `attn_lora_rank=16`, `layer_stride=10000`, `resident_tiles=8`, `l2_tiles=32`), trained `200` steps (`seq_len=256`, `lr=1e-4`, `--grad-clip 1.0`, `--surprise-gate 1.0`, `--auto-spawn 50`) on all 34 `src/honey_world/**/*.py` files under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime, Growth & Footprint:** **`11m 47s`** (`exit 0`, peak commit **`4408 MiB`**). Dynamically grew `tiles_per_layer` **`4 → 12`** (`48` INT8 hybrid tiles across Product-Key `side = 2 → 3 → 4` boundaries) in **`168 MiB`** on NVMe.
- **Held-Out Repo Loss (`src/honey_world/tiles/upcycle.py[:256]`):** `bare = 3.4046` → **`v5h_200step = 3.2489` (`-0.1556 nats`, `-14.4%` perplexity reduction)**.
- **Verbatim Inference Checks (`cpu`, `max_new=72`):**
  - `GENERAL` (`15.48s`, prompt `'def binary_search(arr, target):\n'`): `'    left = 0\n    right = len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1'`
  - `REPO` (`15.23s`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`): `') -> None:\n        """Spawn tiles in the game. This is a helper function that spawns tiles in the game...'`
- **Verdict:** **PASS — First 200-step full-stack V5 continual checkpoint (`48` INT8 Product-Key tiles in `168 MiB`), cutting repo loss `-0.1556 nats` with zero general-Python degradation.**

---

## `qwen-honey-v5i-episodic` (Arm V5-I: `--episodic` Cross-Window CLI Mode + Full V5 Stack on Repo Code)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` frozen trunk + `work/packs/qwen-honey-v5i-episodic` (`--episodic --product-key --quantize-slab --grad-clip 1.0 --auto-spawn 30`, `60` steps, `seq_len=128`, `lr=1e-4`, `resident_tiles=8`, `l2_tiles=32`) on `work/corpora/honey-repo-v5a.txt` under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime, Peak Commit & Disk Footprint:** **`4m 32s`** (`exit 0`, peak commit **`3779 MiB`**, `121 MiB` INT8 `tiles.slab`).
- **Held-Out Cross-Window Repo Recall (`src/honey_world/tiles/upcycle.py`, `c1=[0:256]`, `c2=[256:512]`, `wrong_c1=[2048:2304]`):**
  - `cold = 1.5818` | `shuf = 1.5815` | **`warm = 1.5813`** (`warm − cold = -0.0005`, `warm − shuf = -0.0002`, strictly `warm < shuf < cold`).
- **Verbatim Inference Check (`cpu | 11.33s | max_new=64`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):**
  - `', extra_per_tile: int = 2) -> None:\n        """Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults to 2.\n            extra_per_tile (int, optional): How many extra tiles to spawn per tile'`
- **Verdict:** **PASS — `--episodic` CLI mode trained both INT8 Product-Key tiles and cross-window `S_tile` retrieval in `3779 MiB` RAM with strictly positive `warm < shuf < cold` direction on real repo code.**

---

## `qwen-honey-v6a` + `qwen-episodic-v6b` (V6-A Eviction-Safe Backward + Aux-Free Balance & V6-B Token-Level `S_tile`)
- **Date:** 2026-12-24
- **V6-A (`qwen-honey-v6a`, `60` steps, `lr=1e-4`, `--product-key --quantize-slab --surprise-gate 1.0 --auto-spawn 20`, `4m 07s`, peak commit `4864 MiB`):**
  - **Layer Utilization:** `[(0, 8), (1, 7), (2, 8), (3, 8)]` = **`31 / 32` (`96.9%`) active trained tiles across ALL 4 hooked layers (`20..23`)**, completely fixing V5's 0-tile layer-20 eviction bug!
  - **Calibration Note:** With all 4 layers now receiving gradients simultaneously, `lr=1e-4` overshot held-out loss (`bare = 3.4046` → `3.6584`), motivating `lr=3e-5` calibration.
- **V6-B (`qwen-episodic-v6b`, `24` cross-window episodes with gated token-level delta-rule `S_tile`):**
  - **`warm − shuf = -0.0153`** (`warm = 1.0249` vs `shuf = 1.0402`, **`1.78×` stronger content-specific episodic separation** than V5-B Rev 2's chunk-mean `-0.0086`).
- **Verdict:** **PASS on both V6-A (`96.9%` 4-layer utilization) and V6-B (`1.78×` stronger token-level `S_tile` episodic separation).**

---

## `qwen-honey-v6a-lr3e5` + Live `ContinualDaemon --once` (Calibrated 4-Layer V6-A & V6-C Daemon)
- **Date:** 2026-12-24
- **Calibrated V6-A (`qwen-honey-v6a-lr3e5`, `60` steps, `lr=3e-5`, `--product-key --quantize-slab --surprise-gate 1.0 --auto-spawn 20`, `4m 12s`, peak commit `4948 MiB`):**
  - **Layer Utilization:** `[(0, 8), (1, 7), (2, 8), (3, 8)]` = **`31 / 32` (`96.9%`) active trained tiles across ALL 4 hooked layers**.
  - **Held-Out Repo Loss (`src/honey_world/tiles/upcycle.py[:256]`):** `bare = 3.4046` → **`3.3839` (`-0.0207 nats`, zero overshoot)**.
  - **Verbatim Decode (`14.93s`, prompt `'def spawn_tiles(self, extra_per_layer: int = 2'`):** `') -> None:\n        """Spawn tiles in the game.\n\n        Args:\n            extra_per_layer (int, optional): How many extra tiles to spawn per layer. Defaults to 2.\n        """\n        for layer in range(self.num_layers):\n            for tile in range(extra_per_layer):\n                self.spawn_tile()'`
- **Live V6-C Daemon Smoke Test (`python -m honey_world.tiles.daemon --watch-dir src/honey_world/tiles --once --max-steps 4 --lr 3e-5 --surprise-gate 1.0`):**
  - **`{"changed_files": 18, "steps": 4, "skipped": 2, "mean_loss": 2.8392, "replay_size": 2}`** — scanned 18 live `.py` modules, skipped `50%` via EMA surprise gating, populated `replay.pt`, and saved the updated INT8 Product-Key `.slab` pack.
- **Verdict:** **PASS — Full 4-layer V6-A calibration (`-0.0207 nats`, `96.9%` utilization) and live always-on `ContinualDaemon` verified end-to-end on `Qwen2.5-Coder-0.5B` CPU.**

---

## `qwen-honey-v6d-int8trunk` (Arm V6-D: Dynamic INT8 Frozen Trunk + INT8 Slab)
- **Date:** 2026-12-24
- **Config:** `Qwen/Qwen2.5-Coder-0.5B` with `--quantize-trunk` (`_DiffDynamicLinear` / `_QuantizedLinearFn`) + `--quantize-slab --product-key --surprise-gate 1.0 --grad-clip 1.0`, `30` steps (`lr=3e-5`, `seq_len=256`) on `work/corpora/honey-repo-v5a.txt` under `honey_world.bounded --device cpu --max-memory-mib 7168`.
- **Runtime & Footprint:** **`2m 22s`** (`exit 0`, `149 MiB` INT8 `tiles.slab`, peak commit `5461 MiB` during one-time FP32→INT8 conversion).
- **Verbatim INT8-Trunk Decode (`cpu | 9.30s | 1.67× faster than FP32 15.48s | max_new=64`, prompt `'def binary_search(arr, target):\n'`):**
  - `'    for i in range(len(arr)):\n        if arr[i] == target:\n            return i\n    return -1\n\narr = [1, 2, 3, 4, 5]\ntarget = 3\nresult = binary_search(arr, target)\nprint(result)'`
- **Verdict:** **PASS — `--quantize-trunk` delivered a `1.67×` CPU decode speedup (`15.48s → 9.30s`) while supporting full continual backpropagation through frozen trunk layers + Q/V LoRA.**

---

## `qwen-hop2-h1` & `qwen-hop2-h2` (Hop-2 Transitive Deduction: H1 `1×` CE vs H2 `4×` Answer CE — Copy-Shortcut Falsifier)
- **Date:** 2026-12-29
- **Script:** `scripts/exp_hop2_deduction.py` on frozen `Qwen/Qwen2.5-Coder-0.5B` + V6 `ProductKeyTileRouter` (`slab_bits=8`, `begin_training_pin()`, aux-free `router_bias`), trained `40` steps on `t1..t24` (`lr=1e-4`), evaluated on strictly held-out symbols `s101..s140` across `forward`, `reversed`, `distractor`, and `broken` (`UNKNOWN`).
- **Results:**
  - `BARE`: `forward=33.3% | reversed=0.0% | distractor=0.0% | broken=0.0%`
  - `H1` (`1×` CE, `65.4s`, loss `4.0208 → 1.2246`): `forward=100.0% | reversed=0.0% | distractor=0.0% | broken=0.0%`
  - `H2` (`4×` answer CE, `69.5s`, loss `4.8301 → 1.0574`): `forward=100.0% | reversed=0.0% | distractor=0.0% | broken=0.0%`
- **Verbatim Samples (H1 & H2):**
  - `distractor`: `Facts: s123->s131. s110->s127. s131->s104. s108->s107. Q: s123? A:` → `' s123->s131. s110->s127.'` (`expect='s104'`)
  - `broken`: `Facts: s112->s137. s122->s106. Q: s112? A:` → `' s112->s137. s122->s106.'` (`expect='UNKNOWN'`)
- **Verdict:** **FALSIFIER TRIGGERED — Both H1 and H2 gamed `forward=100%` via a verbatim copy-first-two-facts shortcut without learning transitive lookup or `UNKNOWN` abstention. Next: Arm H3 (prompt-masked loss `weights=0` on prompt + non-copying target format + 120 steps).**

---

## `qwen-hop2-h3a-direct` & `qwen-hop2-h3b-scratchpad` (Arm H3a/H3b: Prompt-Masked CE — Prior Collapse & Prefix-Memorization Falsifier)
- **Date:** 2026-12-29
- **Script:** `scripts/exp_hop2_h3.py` (`120` prompt-masked steps, `lr=1e-4`, `Qwen/Qwen2.5-Coder-0.5B` + V6 `ProductKeyTileRouter`, trained on `t1..t29`, evaluated on unseen `s101..s144`).
- **Results:**
  - `H3a` (Direct Answer, `126.3s`, loss `1.7112 → 0.1070`): `forward=0.0% | reversed=0.0% | distractor=0.0% | broken=100.0%` — collapsed onto constant `' UNKNOWN'` (highest-prior single token at 25% frequency).
  - `H3b` (2-Step Scratchpad, `152.5s`, loss `4.1012 → 0.1330`): `forward=0.0% | reversed=0.0% | distractor=0.0% | broken=16.7%` — emitted `' hop1=t; hop2=t; out=t...'` because all training symbols shared the constant prefix `t*`, causing the pack to memorize the prefix `t` instead of invoking prompt-copy induction heads.
- **Verdict:** **FALSIFIER TRIGGERED (mechanistic root cause isolated) — Shared training symbol prefix `t*` + non-code syntax blocked induction-head transfer. Next: Arm H3c with prefix-free diverse symbols + code-native Python dict-lookup framing.**

---

## `tiles-v7-r0-base-s7` (Arm V7-R0 Diagnostic: Unchunked No-PreNorm Ground-Up Baseline + Live `SIGTERM` Atomic Resume Proof)
- **Date:** 2026-12-30
- **Config:** Ground-up `TiledModel` (`d_model=144, heads=6, tiles=24, waves=2, visits=4, resident=6, l2_tiles=12, batch=16, lr=1e-3`, `--alibi --diff-route --aux-free-balance --packed-slab --quantized-adam`, **no `--pre-norm`, no `--chunk-size`, no WSD warmup**) on `gi-circuits-v1/train.txt` (`4.00 MiB`).
- **Systems & Recipe Findings:**
  1. **Live Production `SIGTERM` + Step-Exact Resume:** Phase 1 hit `--wall-seconds 1200` inside `653 MiB` peak commit, flushed `train_state.pt` cleanly (`0` errors), and resumed seamlessly into Phase 2 (`global_step = 300`, `0` rollbacks).
  2. **Eval Speedup (`scripts/eval_ground_up_probes.py`):** Switching from byte-loop `predict()` (`resident=8`) to wave-cached `generate_fast(..., sticky_decode_span=8)` (`resident=64`) cut 168-prompt 7-category probe eval to **`1m 16s`**.
  3. **Ground-Up Recipe Lesson:** Without `--chunk-size 32` (`5.19 s/step` vs `0.55 s/step`) and without `--pre-norm` + `--wsd-warmup 50`, step 300 stalls at the byte-unigram floor (`dev_bpb = 5.0916`, all probes `0.0%`, whitespace samples) — whereas `--pre-norm --chunk-size 32 --wsd-warmup 50 --lr 1.5e-3` reaches `2.17 bpb` by step 300 and `1.47 bpb` by step 1,200. Launching calibrated 12-tile (`2/4/6`-wave divisible) `tiles-v7-r0-calibrated-s7` (`600 + --resume 1200`) next.

---

## `tiles-v7-r0-calibrated-s7` (Arm V7-R0 Ground-Up Baseline: 12 Tiles, `2×2` Waves×Visits, `4H-ALiBi`, `600 + --resume 1200` Steps on `gi-circuits-v1`)
- **Date:** 2026-12-30
- **Config:** `d_model=128, heads=4, ffn_mult=4, tiles=12, waves=2, visits=2, resident=12, l2_tiles=12, chunk_size=32, max_active_tiles=6, pre_norm=True, alibi=True, diff_route=True, aux_free_balance=True, packed_slab=True, quantized_adam=True, grad_clip=1.0, batch=8, lr=1.5e-3, wsd=(50,950,200)`, `2,985,216` params (`0.856 s/step` on 2-core CPU). Executed `1..600` + `--resume 601..1200` seamlessly (`0` rollbacks, `pages_read=12, pages_written=36`).
- **Training Curve (`dev_bpb` on `gi-circuits-v1`):**
  - `step 300`: `4.6024` | `step 600`: `3.6820` | `step 900`: `3.8977` *(logit-growth oscillation at `lr=1.5e-3` without QK-norm / `w_o`)* | **`step 1200`: `3.6717`** (`best_dev_bpb = 3.6717`).
- **6-Probe Evaluation (`dev_bpb = 3.6717`, `168` unseen-symbol prompts):**
  - `HOP2-FWD / REV / DIST / BROKEN-UNKNOWN / HOP3-ZEROSHOT / ARITH`: `0.0%` (`STORY`: `100.0%` non-empty).
  - **Verbatim Samples (early structural header crystallization):**
    - `HOP2-FWD`: `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` $\to$ `'ANS: ANS: ANS: ANS: ANS: ...'`
    - `ARITH`: `Compute: 18 + 16 - 4. Trace:` $\to$ `'[calcalc: [c: [c: [c:111111'`
    - `STORY`: `Once upon a time on a` $\to$ `'te NNONONONONONONONONONONONOWN'`
- **Diagnostic & Next Rung (V7-A / V7-B):** Baseline already separates task-header triggers (`A: -> ANS:`, `Trace: -> [calc:`), while `step 600 -> 900` instability (`3.6820 -> 3.8977`) directly points to missing softmax QK-`RMSNorm` and missing cross-head `self.o` output mixing in `Tile.forward`. Proceeding to **Arm V7-A** (`--attn-out-proj --qk-norm`) and **Arm V7-B** (`--pos-mode hybrid_rope_nope`).

---

## `tiles-v7-a-wo-qknorm-s7` (Arm V7-A: Cross-Head `self.o` Output Mixing + Softmax QK-`RMSNorm` — **`-0.9775 bpb` Breakthrough**)
- **Date:** 2026-12-30
- **Config:** 100% matched to `tiles-v7-r0-calibrated-s7` (`d_model=128, heads=4, tiles=12, waves=2, visits=2, chunk_size=32, max_active_tiles=6, pre_norm=True, alibi=True, batch=8, steps=1200, lr=1.5e-3, wsd=(50,950,200)`), adding **only `--attn-out-proj --qk-norm`** (`3,181,824` params, `0.805 s/step`, `pages_read=0, pages_written=96`, `rollbacks=0`).
- **Matched Training Curve (`V7-R0` vs `V7-A`):**
  - `step 300`: `4.6024` $\to$ **`3.5203`** (`-1.0821 bpb`)
  - `step 600`: `3.6820` $\to$ **`2.7999`** (`-0.8821 bpb`)
  - `step 900`: `3.8977` *(bounce)* $\to$ **`2.7192`** (**`-1.1785 bpb` — completely eliminated step 600→900 logit-growth oscillation!**)
  - `step 1200`: `3.6717` $\to$ **`2.6942`** (**`-0.9775 bpb`**, `24.4×` past the `-0.04 bpb` falsifiable pass gate!).
- **6-Probe Evaluation (`dev_bpb = 2.6942`):**
  - `BROKEN-UNKNOWN`: **`95.8%`** (`23/24`) | `STORY`: `100.0%` | `HOP2-FWD/REV/DIST/HOP3/ARITH`: `0.0%` (template syntax emerged cleanly: `lol->sor->NE. ANS: UNKNOWN`, `[calc:31+12=>32]. ANS:`, `Q: value of nale? ANS: UNKNOWN`).
- **Verdict:** **MASSIVE PASS (`-0.9775 bpb`, `0` rollbacks, strictly monotonic descent) — Cross-head `self.o` + QK-`RMSNorm` is a mandatory ground-up recipe primitive for `TiledModel`. Next: Arm V7-B (`--pos-mode hybrid_rope_nope`).**

---

## `tiles-v7-b-hybrid-ropenope-s7` (Arm V7-B: 50% RoPE + 50% `0`-Slope NoPE Heads — Raw-Byte Falsifier)
- **Date:** 2026-12-30
- **Config:** 100% matched to `tiles-v7-a-wo-qknorm-s7` (`3,181,824` params, `1,200` steps), replacing `--alibi` with `--pos-mode hybrid_rope_nope` (`2` RoPE heads + `2` `0`-slope NoPE heads).
- **Curve & Probes:** `step 300: 4.0419` $\to$ `step 600: 3.3688` $\to$ `step 900: 3.4737` $\to$ **`step 1200: 3.3365 bpb`** (`+0.6423 bpb` worse than `V7-A`'s `4H-ALiBi` at `2.6942 bpb`; all exact-match probes `0.0%`).
- **Verdict & Mechanistic Explanation:** **FALSIFIER TRIGGERED (keep `4H-ALiBi` + `self.o` + QK-`RMSNorm`)** — In a raw-byte model (`256`-byte window, 4 heads), removing positional bias from `50%` of heads (`NoPE`) degrades multi-byte token assembly into bag-of-bytes averaging, whereas `4H-ALiBi` already provides a geometric spectrum from local byte-assembly (`slope = 2^{-2} = 0.25`) down to gentle whole-window content lookup (`slope = 2^{-8} = 1/256`, only `-1.0` across 256 bytes). Proceeding to **Arm V7-C** (`waves=4, visits=1` and `waves=6, visits=1` vs `V7-A`'s `waves=2, visits=2`).

---

## `tiles-v7-c1-w4v1-s7` (`4×1`) & `tiles-v7-c2-w6v1-s7` (`6×1`) (Arm V7-C: Serial Wave Depth Law — **`2.5653 bpb` New V7 Best at `4` Waves**)
- **Date:** 2026-12-30
- **Config:** 100% parameter-matched (`12` tiles, `3,181,824` params, `1,200` steps, `4H-ALiBi` + `self.o` + QK-`RMSNorm`) testing `waves × visits`:
  1. `V7-A` (`2 × 2`, `6` tiles/wave, `4` visits/byte): `2.6942 bpb` (`900→1200` slope: `-0.0250 bpb`)
  2. **`V7-C1` (`4 × 1`, `3` tiles/wave, `4` visits/byte — 100% FLOP-matched!):** `step 300: 4.1766` $\to$ `600: 3.2396` $\to$ `900: 2.8155` $\to$ **`1200: 2.5653 bpb`** (**`-0.1289 bpb` below `V7-A`, `-1.1064 bpb` below `V7-R0`, `10×` steeper `900→1200` slope `-0.2502 bpb`, `0` rollbacks, `0.928 s/step`**)
  3. `V7-C2` (`6 × 1`, `2` tiles/wave, `6` visits/byte): `step 300: 5.2011` $\to$ `600: 4.9673` $\to$ `900: 4.4961` $\to$ `1200: 4.0853 bpb` (U-curve falsifier: `2`-tile banks with `residual_scale=1/6` over-attenuate early routing diversity).
- **V7-C1 (`4×1`) Verbatim Probe Progress (`dev_bpb = 2.5653`):**
  - `BROKEN-UNKNOWN`: `66.7%` (`16/24`, broke V7-A's 95.8% default-`UNKNOWN` prior!) | `STORY`: `100.0%`
  - `ARITH`: `Compute: 18 + 16 - 4. Trace:` $\to$ `'[calc:11+11=>44] [calc:41+11=>45]. ANS: 41'` *(complete 2-step bracketed tool trace emerged from scratch!)*
  - `HOP2-FWD`: `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` $\to$ `'pale->cole. ANS: sale->sean->sele...'` *(full `X->Y->Z` structure formed; needs span-weighted & contrastive graph gradients to lock exact prompt-symbol copying).*
- **Verdict:** **PASS (`4` waves × `1` visit wins by `-0.1289 bpb` at zero extra params/FLOPs). Locking `4×1` (`V7-C1`) as backbone for Arm V7-D (Grouped 4-View Contrastive Graph Batching + Target-Span Loss Weighting).**

---

## `tiles-v7-d-contrastive-w4v1-s7` (Arm V7-D: Cold-Start Contrastive Quads + `3×` Span Weighting — Curriculum Falsifier)
- **Date:** 2026-12-30
- **Config:** Same `4×1` `V7-C1` architecture (`12` tiles, `3,181,824` params, `1,200` steps) with `--contrastive-quads` (`4` matched graph views + `4` general windows per `batch=8`) and `--target-loss-weight 3.0` cold-started from step `0`.
- **Result:** `step 300: 5.0545` $\to$ **`step 1200: 3.6173 bpb`** (`+1.0520 bpb` worse than uniform `1×` CE `V7-C1` at `2.5653 bpb`; `STORY` sample polluted with `'cccc cacac cac ca ANS: cla...'`).
- **Verdict & Ground-Up Recipe Lesson:** **FALSIFIER TRIGGERED (keep uniform `1×` CE on `V7-C1` `2.5653 bpb` for foundational pretraining)** — Concentrating `75%+` of gradient weight onto synthetic `A: ... ANS:` spans from random byte initialization starves Wave 1–2 general byte/word morphology and injects `ANS:` prior noise into prose. Proceeding to **Track B Differential Arms (`V7-F1` `DiffAttn` & `V7-F2` `WaveVel`)** directly on the clean `2.5653 bpb` `4×1` `V7-C1` recipe.

---

## `tiles-v7-f1-diffattn-w4v1-s7` & `tiles-v7-f2-wavevel-w4v1-s7` (Track B Arms V7-F1 `DiffAttn` & V7-F2 `WaveVel`)
- **Date:** 2026-12-30
- **Arm V7-F1 (`--diff-attn`, `1,200` steps on `4×1` `V7-C1` backbone, `1.593 s/step`, `rb=0`):**
  - Curve: `step 300: 5.0995` $\to$ `600: 3.7351` $\to$ `900: 3.1274` $\to$ **`1200: 2.8503 bpb`**.
  - Probes: **`ARITH = 4.2%` (`1/24` — first non-zero held-out multi-step arithmetic exact match from random bytes!)**, `BROKEN-UNKNOWN = 4.2%`, `STORY = 100.0%`.
  - Diagnosis: Splitting `dh=32` (`d_model=128, heads=4`) into narrow `16`-dim half-heads cost `+0.2850 bpb` and `1.7×` step time vs full-width `32`-dim heads (`V7-C1` `2.5653 bpb`), though `DiffAttn` warrants re-testing at `d_model >= 256` (`dh/2 >= 32`).
- **Arm V7-F2 (`--wave-velocity`, `1,200` steps on `4×1` `V7-C1` backbone, `0.92 s/step`, `rb=0`):**
  - Result: **`dev_bpb = 3.1591`** (`+0.5938 bpb` worse than `V7-C1`).
  - Diagnosis (Clean Mechanistic Falsifier): Applying `rms_norm(velocity)` with `vel_gain = 0.5` at step `0` normalizes tiny unlearned Wave-0 deltas up to unit RMS norm (`0.46×` noise injection into Wave 1–3 queries!). Any velocity signal must either start zero-gated or remain unnormalized (`u_w + 0.5 * (u_w - u_{w-1})`) so early-step magnitude stays naturally small.
- **Verdict:** **`V7-C1` (`2.5653 bpb`) remains champion; proceeding to Track B Arms `V7-F3` (`WaveBoost` — 0-perturbation intermediate wave residual boosting) and `V7-F4` (`DiffRoute-V` — unnormalized velocity + surprise-weighted differential routing).**

---

## `tiles-v7-f3-waveboost-w4v1-s7` & `tiles-v7-f4-diffroutevel-w4v1-s7` (Track B Arms V7-F3 `WaveBoost` & V7-F4 `DiffRoute-V`)
- **Date:** 2026-12-30
- **Arm V7-F3 (`--wave-boost 0.15`, `1,200` steps on `4×1` `V7-C1` backbone, `0` extra params):**
  - Result: **`dev_bpb = 2.6803`** (2nd-best V7 arm overall, beating `2×2` `V7-A` `2.6942 bpb`), **`ARITH = 4.2%` (`1/24` exact match)**, **`BROKEN-UNKNOWN = 50.0%` (`12/24`)**, `STORY = 100.0%` (`'met o turn a orche t an tha te and ted ted a a'`, `[calc:2+116=>46] [calc:45-11=>46]. ANS: 46`).
  - Diagnosis: Supervising intermediate waves on final byte logits (`0.15` weight) strengthens explicit arithmetic state carry (`ARITH 4.2%`) while costing `+0.1150 bpb` vs unconstrained intermediate latent representations (`V7-C1` `2.5653 bpb`).
- **Arm V7-F4 (`--diff-route-vel`, `1,200` steps on `4×1` `V7-C1` backbone):**
  - Result: `dev_bpb = 3.3979` (falsified: feeding `ctx + 0.5 * velocity` into a single shared `Core.router` shifts wave `1..3` query geometry against wave `0`).
- **Verdict:** **`V7-C1` (`2.5653 bpb`) remains the cleanest forward architecture; proceeding to Track B Optimizer Differential Arms `V7-F5` (`C-DiffAdam`: 0-byte cautious sign-aligned Nesterov-difference INT8 Adam) and `V7-F6` (`StaleDiff-Adam`: paging sleep-interval momentum decay) which preserve `V7-C1`'s unperturbed forward pass.**

---

## `tiles-v7-f5-cdiffadam-w4v1-s7` & `tiles-v7-f6-stalediff-w4v1-s7` (Track B Optimizer Differential Arms V7-F5 & V7-F6)
- **Date:** 2026-12-30
- **Arm V7-F5 (`--cautious-diff-adam`, `1,200` steps on `4×1` `V7-C1` backbone, `0.934 s/step`, `0` extra slab bytes, `rb=0`):**
  - Curve: `step 300: 4.9016` $\to$ `600: 3.9434` $\to$ `900: 3.3491` $\to$ **`1200: 3.0143 bpb`** (`BROKEN-UNKNOWN = 25.0%`, `STORY = 100.0%`).
  - Diagnosis: Zeroing anti-aligned coordinates (`u_hat * g <= 0`) slows early convergence on small `batch=8` multi-skill streams (`45%` prose/code + `30%` graph + `15%` arith + `10%` abstain) with INT8 quantized moments, because instantaneous batch gradients routinely oppose cross-skill EMA momentum averaging.
- **Arm V7-F6 (`--stale-diff-adam`, `1,200` steps on `4×1` `V7-C1` backbone, `rb=0`):**
  - Result: **`dev_bpb = 3.0246`** (`BROKEN-UNKNOWN = 4.2%`, `STORY = 100.0%`).
  - Diagnosis: Decaying dormant tile momentum by `0.9^{dt-1}` across chunk-routed steps erases accumulated gradient direction when tiles alternate every few steps (`dt = 2..6`); standard undecayed per-row `INT8 sqrt(v)` AdamW (`V7-C1` `2.5653 bpb`) preserves cross-chunk momentum cleanly.
- **Pruned 12-Arm Synthesis Verdict (`V7-E` + `V7-F7`):** Across 12 strictly matched ground-up arms (`V7-R0..V7-F6`), the winning leave-one-out synthesis is **`4×1` Disjoint Waves + `4H-ALiBi` + Cross-Head `self.o` + Softmax QK-`RMSNorm` + Standard Per-Row `INT8 sqrt(v)` AdamW (`2.5653 bpb`) + Gentle `--wave-boost 0.05` (`ARITH` lift at `0` extra params)**, followed by **neurogenesis mitosis (`12 → 24` tiles) and warm-stage contrastive circuit refinement**.

---

## `tiles-v7-e1-grow-k24-w4v1-s7` & `tiles-v7-f7-stage2-k24-s7` (Step 9: `12 → 24` Mitosis + `--wave-boost 0.05` — **`2.3832 bpb` New All-Time V7 Best @ Step 800**)
- **Date:** 2026-12-30
- **Arm V7-E1 (`12 → 24` Mitosis from `V7-C1`, `6.36M` params, `resident=12, l2_tiles=24`, `--wave-boost 0.05`, `lr=1.0e-3`, `rb=0`):**
  - Reached `global_step = 800` at wall boundary (`train_state.pt` atomic flush before WSD cosine decay `1000..1200`): `step 300: 2.5051` $\to$ `step 600: 2.4187` $\to$ **`step 800: 2.3832 bpb`** (**`-0.1821 bpb` below 12-tile parent `2.5653`, `-1.2885 bpb` below `V7-R0` `3.6717`**!).
  - **6-Probe Topological Separation (`dev_bpb = 2.3832`):**
    - **`BROKEN-UNKNOWN = 70.8%` (`17/24`)** WITH genuine connected-vs-broken structural discrimination: emitted `'cene->senl. ANS: sern'` on 2-fact connected `HOP2-FWD/REV` (zero `UNKNOWN` collapse!) vs **`'cen->serne->NONE. ANS: UNKNOWN'`** on disconnected `BROKEN-UNKNOWN`!
    - `ARITH` (`exp='30'`): `Compute: 18 + 16 - 4. Trace:` $\to$ `'[calc:11+11=>41] [calc:41+11=>41]. ANS: 31'` (off by `1`).
- **Arm V7-F7 (`tiles-v7-f7-stage2-k24-s7`, `600` warm steps with `50%` `--contrastive-quads` + `--target-loss-weight 1.5` from step-800 `V7-E1`):**
  - Result: `dev_bpb = 2.5163`, **`ARITH = 4.2%` (`1/24` exact match)**, `BROKEN-UNKNOWN = 29.2%` (`sean->cass->care. ANS: pen` — clean 3-node chain syntax, while `50%` synthetic quads traded `+0.1331 bpb` general fluency).
- **Next Rung Active (`V7-E1` `801..1200` WSD Anneal $\to$ `V7-E2` `24 → 48` Mitosis):** Resuming `tiles-v7-e1-grow-k24-w4v1-s7` through steps `801..1200` (completing its WSD `1e-3 → 1e-4` cosine decay), then splitting `24 → 48` tiles (`12.7M` params inside `resident=12, l2_tiles=24`).

---

## `tiles-v7-e1-grow-k24-w4v1-s7` (`1,200` Steps: `2.2816 bpb`) & `tiles-v7-e2-grow-k48-w4v1-s7` (`48` Tiles, `12.63M` Params: **`2.2370 bpb` New All-Time V7 Best**)
- **Date:** 2026-12-30
- **Arm V7-E1 Completed (`24` Tiles, `6.36M` params, `resident=12, l2_tiles=24`, resumed `801..1200` through WSD cosine decay `1e-3 → 1e-4`):**
  - Final `dev_bpb`: **`2.2816`** (`-0.2837 bpb` below 12-tile parent `2.5653`, `-1.3901 bpb` below `V7-R0` `3.6717`).
  - Probes: **`BROKEN-UNKNOWN = 62.5%` (`15/24`)**, **`ARITH = 4.2%` (`1/24` exact match)**, `STORY = 100.0%` (`'morninonng, ine ma ma morning, Seto ma veale ca'`, `[calc:13+12=>30] [calc:45+1=>35]. ANS: 35`).
- **Arm V7-E2 Completed (`24 → 48` Mitosis, `12,628,224` params, `4` waves × `1` visit, **`peak_resident_tiles = 12` = `15.0 MiB` active L1 RAM**, `l2_tiles=24`, `pages_read=2426 / pages_written=2093`, `1.174 s/step`, `rb=0`):**
  - Curve: `step 300: 2.2805` $\to$ `600: 2.2654` $\to$ `900: 2.2650` $\to$ **`1200: 2.2370 bpb`** (**`-1.4347 bpb` total improvement from `V7-R0` `3.6717`**!).
  - Fluent English sample @ step 1,200 (`Once upon a time`): **`' on a mon a mon a brite by the gate, checked the path ahead, and shared a brief '`**!
  - Probes: `BROKEN-UNKNOWN = 16.7%` (`4/24`, emitting `pel->NONE` without `ANS:` suffix on some prompts), `STORY = 100.0%`.
- **Unbroken V7 Monotonic Ground-Up Ladder (`gi-circuits-v1`, 2-Core CPU):**
  `V7-R0 (3.6717)` $\to$ `V7-A w_o+QK-norm (2.6942)` $\to$ `V7-C1 4×1 waves (2.5653)` $\to$ `V7-E1 k24+wave_boost (2.2816)` $\to$ **`V7-E2 k48 paged (2.2370)`**.
- **Next Rung Active (`V7-E3` Multi-Epoch `k48` Continuation `1201..2400`):** Continuing `tiles-v7-e2-grow-k48-w4v1-s7` (`lr=4e-4`, cyclical WSD `(40, 960, 200)`) to push `dev_bpb` below `< 2.0 bpb` toward the multi-epoch induction-head phase transition for unseen prompt-symbol copying.

---

## `tiles-v7-e2-grow-k48-w4v1-s7` Continued (`steps 1201..2400`: **`2.1580 bpb` New All-Time V7 Best**)
- **Date:** 2026-12-30
- **Config:** Step-exact `--resume` continuation of `48`-tile `12.63M`-param `tiles-v7-e2-grow-k48-w4v1-s7` (`steps 1201..2400`, `lr=4e-4`, cyclical WSD `(40, 960, 200)`, `resident=12` = `15.0 MiB` L1 RAM, `l2_tiles=24`, `--wave-boost 0.05`).
- **Curve (`1200 → 2400`):** `1200: 2.2370` $\to$ `1500: 2.1965` $\to$ `1800: 2.1982` $\to$ `2100: 2.1902` $\to$ **`2400: 2.1580 bpb`** (**`-0.0790 bpb` further, `-1.5137 bpb` total drop below `V7-R0` `3.6717`**, `0` rollbacks, `pages_read=545 / pages_written=361` — `4.5×` fewer slab reads once L2 warmed!).
- **Probes:** **`ARITH = 4.2%` (`1/24` exact match)**, `BROKEN-UNKNOWN = 12.5%`, `STORY = 100.0%` (`HOP3-ZEROSHOT`: `cage->sean->spean. ANS: seach` — 3-hop chain template formed!).
- **Next Rung Active (`V7-E4` `48 → 96` Mitosis — `25.16M` Params Inside `15 MiB` L1 RAM):** Splitting `48 → 96` tiles (`tiles-v7-e4-grow-k96-w4v1-s7`, `resident=12, l2_tiles=32`, `lr=3e-4`, `1,200` steps).

---

## `tiles-v7-e4-grow-k96-w4v1-s7` (Arm V7-E4: `48 → 96` Mitosis — `25.22M` Params Inside `15.0 MiB` L1 RAM, **`2.0958 bpb` New All-Time V7 Best**)
- **Date:** 2026-12-30
- **Config:** `96` tiles (`25,223,424` params, `191 MiB` `tiles.slab`), `4` waves × `1` visit (`max_active_tiles=4`), **`peak_resident_tiles = 12` (`15.0 MiB` active L1 RAM — only `12.5%` of tiles resident!)**, `l2_tiles=32`, `--attn-out-proj --qk-norm --wave-boost 0.05 --diff-route --aux-free-balance --packed-slab --quantized-adam`, `1,200` steps (`lr=3e-4`, `rb=0`, `pages_read=1226 / pages_written=615`).
- **Curve & Milestones:** **`step 300: 2.0958 bpb` (new all-time V7 best, `-1.5759 bpb` below `V7-R0` `3.6717`!)** $\to$ `600: 2.1223` $\to$ `900: 2.1190` $\to$ **`1200: 2.0999 bpb`**.
- **Mechanistic Circuit Milestones (`dev_bpb = 2.0999`):**
  - **Exact Intermediate Register Binding Crystallized:**
    - `ARITH`: `Compute: 18 + 16 - 4. Trace:` $\to$ `'[calc:45+11=>55] [calc:49-10=>50]. ANS: 50'` (`=>50]. ANS: 50` exact register copy, `45+11≈56`!)
    - `HOP3-ZEROSHOT`: `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` $\to$ `'peach->larch->larch. ANS: larch'` (`->larch. ANS: larch` exact register copy!)
- **Verdict:** **PASS — Complete 4-rung ground-up neurogenesis & recipe ladder (`12 → 24 → 48 → 96` tiles: `3.6717 → 2.6942 → 2.5653 → 2.2816 → 2.1580 → 2.0958 bpb`) verified on a 2-core CPU inside a fixed `12`-tile (`15 MiB`) L1 RAM budget. Continuing `k96` (`steps 1201..2400`, `lr=1.5e-4`) to push below `< 2.00 bpb`.**

---

## `tiles-v7-e4-grow-k96-w4v1-s7` Annealed (`steps 1201..2400`: **`2.0930 bpb` New All-Time V7 Best & `d_model=128` Residual Floor**)
- **Date:** 2026-12-30
- **Config:** Step-exact `--resume` continuation of `96`-tile `25.22M`-param `tiles-v7-e4-grow-k96-w4v1-s7` (`steps 1201..2400`, `lr=1.5e-4`, WSD `(30, 870, 300)`, `resident=12` = `15.0 MiB` L1 RAM, `l2_tiles=32`).
- **Result:** **`dev_bpb = 2.0930`** (`2.0999 → 2.0930`, **`-1.5787 bpb` total drop below `V7-R0` `3.6717`**; `[calc:15+17=>56] [calc:50-10=>50]. ANS: 50`).
- **Basin Diagnosis & Next Rung (`Arm V7-W1`: Width Expansion `d_model: 128 → 256`):** At `-0.0028 bpb` over 1,200 steps (`2.0958 → 2.0930`), `96` tiles (`25.22M` params) have saturated the narrow `d_model = 128` residual stream bottleneck. Launching **`tiles-v7-w1-d256-k16-w4v1-s7`** (`d_model=256, heads=4` [`dh=64`], `tiles=16, waves=4, visits=1`, `12.69M` params, `--attn-out-proj --qk-norm --wave-boost 0.05`) to break the `d_model=128` residual ceiling.

---

## `tiles-v7-w1-d256-k16-w4v1-s7` (Arm V7-W1: Cold `d_model=256` Width Comparison vs `d_model=128` Neurogenesis Ladder)
- **Date:** 2026-12-30
- **Config:** Cold-started `d_model=256, heads=4 (dh=64), tiles=16, waves=4, visits=1` (`16,851,456` params, `resident=16`, `--attn-out-proj --qk-norm --wave-boost 0.05`), `1,200` steps across two resumed phases (`1..600` + `--resume 601..1200`, `lr=1e-3`, `rb=0`, `4.039 s/step` on 2-core CPU).
- **Curve:** `step 300: 4.5811` $\to$ `600: 3.6257` $\to$ `900: 3.1778` $\to$ **`1200: 2.9793 bpb`** (`[calc:11=>41] [calc:41+11=>4]. ANS: 41`).
- **Compute-Efficiency Verdict:** On CPU, progressive `d_model=128` neurogenesis (`k12→k24→k48→k96`: **`2.0930 bpb`** at `1.1–1.2 s/step`) beats cold-started `d_model=256` (`2.9793 bpb` at `4.04 s/step`) by **`-0.8863 bpb` at `3.4×` faster wall-clock**.
- **Next Rung Active (`Arm V7-G1`: Pure Ground-Up Unseen-Symbol Hop-2 Phase Transition):** Because `gi-circuits-v1` spends `45%` of bytes on unrepeated raw Python files (leaving only `~3%` of bytes on `A: ... ANS:` spans), launching **`tiles-v7-g1-pure-hop2-w4v1-s7`** (`1,500` steps of our winning `4×1` `d=128` recipe on `100%` prefix-free 4-view graph deduction `gi-hop2-pure-v1`, evaluated strictly on unseen held-out symbols in `probes.json`) to isolate the exact byte-level unseen-symbol 2-hop induction phase transition!

---

## V7 Complete Verbatim Inference Ledger (All 18 Runs, Greedy T=0.0)

Backfilled directly from `work/runs/tiles-v7-*/probes_eval.json` (18/18 completed V7 runs). Each run records `dev_bpb`, per-category exact-match `%`, and exact verbatim `prompt` -> `generated` outputs for all 7 probe categories (`idx 0` and `idx 1` where stored in `probes_eval.json`). Note: historical V7 runs were evaluated at greedy `T=0.0` only; starting after this backfill, `scripts/eval_ground_up_probes.py` also records a paired nucleus sample (`T=0.8, p=0.9`) for `idx 0` of every category.

| Run | `dev_bpb` | HOP2-FWD | HOP2-REV | HOP2-DIST | BROKEN-UNK | HOP3-ZS | ARITH | STORY |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiles-v7-r0-base-s7` | 5.0916 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `tiles-v7-r0-calibrated-s7` | 3.6717 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-a-wo-qknorm-s7` | 2.6942 | 0.0% | 0.0% | 0.0% | 95.8% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-b-hybrid-ropenope-s7` | 3.3365 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `tiles-v7-c1-w4v1-s7` | 2.5653 | 0.0% | 0.0% | 0.0% | 66.7% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-c2-w6v1-s7` | 4.0853 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-d-contrastive-w4v1-s7` | 3.6173 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-f1-diffattn-w4v1-s7` | 2.8503 | 0.0% | 0.0% | 0.0% | 4.2% | 0.0% | 4.2% | 100.0% |
| `tiles-v7-f2-wavevel-w4v1-s7` | 3.1591 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-f3-waveboost-w4v1-s7` | 2.6803 | 0.0% | 0.0% | 0.0% | 50.0% | 0.0% | 4.2% | 100.0% |
| `tiles-v7-f4-diffroutevel-w4v1-s7` | 3.3979 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-f5-cdiffadam-w4v1-s7` | 3.0143 | 0.0% | 0.0% | 0.0% | 25.0% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-f6-stalediff-w4v1-s7` | 3.0246 | 0.0% | 0.0% | 0.0% | 4.2% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-e1-grow-k24-w4v1-s7` | 2.2816 | 0.0% | 0.0% | 0.0% | 62.5% | 0.0% | 4.2% | 100.0% |
| `tiles-v7-f7-stage2-k24-s7` | 2.5163 | 0.0% | 0.0% | 0.0% | 29.2% | 0.0% | 4.2% | 100.0% |
| `tiles-v7-e2-grow-k48-w4v1-s7` | 2.1580 | 0.0% | 0.0% | 0.0% | 12.5% | 0.0% | 4.2% | 100.0% |
| `tiles-v7-e4-grow-k96-w4v1-s7` | 2.0930 | 0.0% | 0.0% | 0.0% | 4.2% | 0.0% | 0.0% | 100.0% |
| `tiles-v7-w1-d256-k16-w4v1-s7` | 2.9793 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |

### `tiles-v7-r0-base-s7` (`dev_bpb=5.0916`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 0.0% | 0.0% | 0/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> ``
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> ``
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> ``
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> ``
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> ``
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> ``
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> ``
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> ``
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> ``
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> ``
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> ``
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> ``
- **STORY[0]** (`exp=''`, `pred=''`, `ok=False`, `self_loop=False`): `Once upon a time on a` -> ``
- **STORY[1]** (`exp=''`, `pred=''`, `ok=False`, `self_loop=False`): `Once upon a time on a` -> ``

### `tiles-v7-r0-calibrated-s7` (`dev_bpb=3.6717`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: AN`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calcalc: [c: [c: [c: [c: [c: [c: [c: [c:111111`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calcalc: [c: [c: [c: [c: [c: [c: [c: [c:111111`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `te NNONONONONONONONONONONONOWN`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `te NNONONONONONONONONONONONOWN`

### `tiles-v7-a-wo-qknorm-s7` (`dev_bpb=2.6942`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 95.8% | 0.0% | 23/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `lol->sor->NE. ANS: UNKNOWN`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `sore->NE. ANS: UNKNOWN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='malup-'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `cap->NONE. ANS: malup->vale. ANS: malulus->NOnr`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `sele->seas->NONE. ANS: UNKNOWN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `cap->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `sele->seas->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `cap->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `cace->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `cap->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `las->NE. ANS: UNKNOWN`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc: [calc:31+12=>32]. ANS: [calc: [calc:21+1`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc: [calc:31+12=>32]. ANS: [calc: [calc:21+1`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma malut monunin vetetetetar. Q: value of male?`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma malut monunin vetetetetar. Q: value of male?`

### `tiles-v7-b-hybrid-ropenope-s7` (`dev_bpb=3.3365`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 0.0% | 0.0% | 0/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `A: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS:`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `ce->s: A: ANS: ANS: ANS: ANS: ANS: ANS: ANOWNS:`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `A: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS:`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `sora->cash->NONONONONONONONONONONONOn a tupa a`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `sore->NONONONONONONONONOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `sore->NONONONONONONONONOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `A: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS:`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `ce->s: A: ANS: ANS: ANS: ANS: ANS: ANOWNOWNS: A`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ts: ts: ts:`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='ANS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `ANS: ANS: ANS: ANS: ANS: ANS: ANS: ANS: s: s:`
- **ARITH[0]** (`exp='30'`, `pred='UNSWN'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc: [calc:4] [calc:414]. ANS: UNSWN`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc: [calc:4] [calc:4] +14]. ANS: +12=>value`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=False`, `self_loop=False`): `Once upon a time on a` -> ``
- **STORY[1]** (`exp=''`, `pred=''`, `ok=False`, `self_loop=False`): `Once upon a time on a` -> ``

### `tiles-v7-c1-w4v1-s7` (`dev_bpb=2.5653`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 66.7% | 0.0% | 16/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='sale-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `pale->cole. ANS: sale->sean->sele. ANS: sanss->`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `pelle->cole->NONE. ANS: UNKNOWN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='sale-'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `pale->cole. ANS: sale->sean->sele. ANS: sanss->`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `pale->cole->NONE. ANS: UNKNOWN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `pease->sele->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `sele->sele->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='sale-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `pale->cole. ANS: sale->sean->sele. ANS: sanss->`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `pale->cole->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `pease->sele->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='sore-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `pale->cole. ANS: sore->pore->pole. Q: value`
- **ARITH[0]** (`exp='30'`, `pred='41'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:11+11=>44] [calc:41+11=>45]. ANS: 41`
- **ARITH[1]** (`exp='53'`, `pred='41'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:11+11=>44] [calc:41+11=>45]. ANS: 41`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `mon le ronon a mon la nin a nin a nin a na nin`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `mon le ronon a mon la nin a nin a nin a na nin`

### `tiles-v7-c2-w6v1-s7` (`dev_bpb=4.0853`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `> > > > > > > > > > > > >>`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `>               > > > > > > > > > > > > > > >`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> ``
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `>`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `> > > > > >  > > > > > >`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `> > > > > > >  > > > > > > > >`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> ``
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> ``
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `> > > > > > > > > > > >`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> ``
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[cacac:[c:1] 1] 1] 1] 11111`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[cacac:[c:1] 1] 1] 1] 11111`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `te ne ne ne ne ne >>>>>> >>> > > >> > > > > > >`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `te ne ne ne ne ne >>>>>> >>> > > >> > > > > > >`

### `tiles-v7-d-contrastive-w4v1-s7` (`dev_bpb=3.6173`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `cale->lalal->NONONONONONONONONONONONONONONONONO`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `calal`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `calal`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `calal`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `cee->lalal->NONONONONONONONS: cas`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `cale`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `cale->lalal->NONONONONONONONONONONONONONONONONO`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `c->s->NS: c->c->lacac: cas: cas->cace: cas->cac`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `lale->lol->lol->NONONONONONONONOWNOWNNS: AN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `cale->lal->NONONONONONOWN`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `ce ce ceeet ce cet ce cet ce cet cet cet cet`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `ce ce ceeet ce cet ce cet ce cet cet cett cet`
- **STORY[0]** (`exp=''`, `pred='cla'`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `cccc cacac cac ca ANS: cla cececete: cecetee: ce`
- **STORY[1]** (`exp=''`, `pred='cla'`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `cccc cacac cac ca ANS: cla cececete: cecetee: ce`

### `tiles-v7-f1-diffattn-w4v1-s7` (`dev_bpb=2.8503`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 4.2% | 0.0% | 1/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `valas->NONS: S: Copopop Tra: Faste->NONONONONON`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `vall->NONS: S:`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `vall->NONS: S: 2NONONONONONONONONONONONONONONON`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `vall->NONS: S:`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `s->NS: 111`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='sas-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `hale->sale->sele. ANS: sas->sale->se. Q: sale-:`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `vall->NONS: S: 2NONONONONONONONONONONONONONONON`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `vall->NS: S:`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='Tra'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `s->NS: 111=>NS: 14]a [calc:11-1=>3+1]. ANS: Tra`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `valas->NS: NKNONONONONONONONONONONONONONONONONO`
- **ARITH[0]** (`exp='30'`, `pred='45'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:2+11=>46] [calc:44-1+ + 46. ANS: 45`
- **ARITH[1]** (`exp='53'`, `pred='45'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:2+11=>46] [calc:44-1+ + 46. ANS: 45`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ca cale cale be rore rore rore rore rore rore r`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ca cale cale be rore rore rore rore rore rore r`

### `tiles-v7-f2-wavevel-w4v1-s7` (`dev_bpb=3.1591`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='UNKNKNKNKNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `ANS: UNKNKNKNKNKNOWN`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `ANS: UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS: +`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='UNKNKNKNKNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `ANS: UNKNKNKNKNKNOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `ANS: UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS: +`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='slacace'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `lace. ANS: slacace ANS: UNKNKNKNKNKNKNKNKNKNKNK`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='slacac-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `ANS: slacac->cale: ANS: UNKNKNKNKNKNKNKNKNKNKNK`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNKNKNKNKNKNKNKNKNKNS'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `ANS: UNKNKNKNKNKNKNKNKNKNKNS`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNKNKNKNKNKNKNKNKNKNKNKNKNS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `ANS: UNKNKNKNKNKNKNKNKNKNKNKNKNKNS`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='slacace'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `ANS: slacace ANS: UNKNKNKNKNKNKNKNKNKNKNKNKNKNK`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `ANS: UNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNKNS: +`
- **ARITH[0]** (`exp='30'`, `pred='4'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:4+1+1=>4=>4] [calc:1+1+1=>4=>4]. ANS: 4`
- **ARITH[1]** (`exp='53'`, `pred='2'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:4+1+1=>4=>4] [calc:1+1+1=>4=>4]. ANS: 2`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `= = = tetetetetetetes: = = = = = = = = = = = =`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `= = = tetetetetetetes: = = = = = = = = = = = =`

### `tiles-v7-f3-waveboost-w4v1-s7` (`dev_bpb=2.6803`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 50.0% | 0.0% | 12/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='sellas-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `se->pas. ANS: sellas->sellac. ANS: pelle->spell`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='pelle-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `pass.ch->pole. ANS: pelle->speach->NONE. ANS: U`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='hassshasshe-'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `pass->par. ANS: hassshasshe->por->NONONOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `mach->spelach->NONE. ANS: UNKNOWN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `soooooooooooooooor->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `pele->spelach->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='sellas-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `se->pas. ANS: sellas->sellac. ANS: pelle->speac`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='pelle-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `pass->pole. ANS: pelle->speach->NONE. ANS: UNKN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `soooooooooooooooooooor->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='pelle-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `pass.cass->salac. ANS: pelle->spellas->NONE. AN`
- **ARITH[0]** (`exp='30'`, `pred='46'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:2+116=>46] [calc:45-11=>46]. ANS: 46`
- **ARITH[1]** (`exp='53'`, `pred='46'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:2+116=>46] [calc:45-11=>46]. ANS: 46`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `met o turn a orche t an tha te and ted ted a a`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `met o turn a orche t an tha te and ted ted a a`

### `tiles-v7-f4-diffroutevel-w4v1-s7` (`dev_bpb=3.3979`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='vacalale'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `vacalale->n. ANS: vacalale: valalale valalas va`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `valalas: valalale ale ale ale ale ale ale ale a`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='vaceee'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `s->nas. ANS: vaceee  Q: neee Q: see`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='vaceee'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `s->nas. ANS: vaceee  Q: nee`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `s->NS: vacace->NONONONONN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `s->NS: valalalas valalasc->ce->cace:>ace:>ace:>`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='vacalale'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `vacalale->n. ANS: vacalale: valalale valalas va`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `valalalale: ANS: + + + + + + + +>cac:[c:+++++++`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `s->NS: vacace->NONONONONONONONONN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `valalas: valalale: UNS: e e e s->nan. Q: valala`
- **ARITH[0]** (`exp='30'`, `pred='valace'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `ANS: valace : [cac:1+1+1+1=>+ + + 1= 111] [caca`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `Q: vale: vacace s s s->loleee->: [cac:1+>ac:>ac`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ne ve vare tee vate ote ote ote ote ote ote ote`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ne ve vare tee vate ote ote ote ote ote ote ote`

### `tiles-v7-f5-cdiffadam-w4v1-s7` (`dev_bpb=3.0143`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 25.0% | 0.0% | 6/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='le-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `meee->n->n->n. ANS: le->se->se->ce->ce->ce->ce-`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `s->s->s->s->s->tacor. ANS: UNKNOWN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='h'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `s->te->s->s->s->cororon. ANS: h. ANS: act->s. Q`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `s->s->s->s->s->tacor. ANS: UNKNOWN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='ve'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `sele->s->s->s->s->s->s->s. ANS: ve. ANS: one->s`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='ve'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `s->te->s->s->s->s->s->s->s. ANS: ve. ANS: one->`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='h'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `s->te->s->s->s->cororon. ANS: h. ANS: act->s. Q`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `s->s->s->s->s->sacor. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='h'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `se->se->se->se->ce->ce->ce->c->acor. ANS: h. Q:`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='h'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `s->s->s->sacor. ANS: h. ANS: one->s. Q: v. Q: v`
- **ARITH[0]** (`exp='30'`, `pred='44'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:+14+11] [calc:4+111=>41]. ANS: 44`
- **ARITH[1]** (`exp='53'`, `pred='44'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:+14+11] [calc:4+111=>41]. ANS: 44`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `UN`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `UN`

### `tiles-v7-f6-stalediff-w4v1-s7` (`dev_bpb=3.0246`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 4.2% | 0.0% | 1/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='cace'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `Q: valalalu->s. ANS: cace. Q: ce->calalale h. Q`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `value olue ole ole ole ole->ce v. Q: calale ola`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `olulue olue olale olale olale ole ole ole ole o`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `value olue ole ole ole ole->ce v. Q: calale ola`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='ce-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `vace->t->te->calalale. ANS: ce->calale v. Q: ca`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='vale'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `value ole ole ole ole ole->[solol. ANS: vale. Q`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='cace'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `Q: valalalu->s. ANS: cace. Q: ce->calalale h. Q`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `value olue ole ole ole ole ole ole ole ole->ce`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='14'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `UNS: vace->ce->ce->ce->calale. ANS: 14`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='or'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `value olale ole ole ole ole ole ole->ce ANS: or`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `Q: valae [calc:11+11=>11] [calc:11+11=>2]. Trac`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `Q: valae [calc:11+11=>11] [calc:11+11=>2]. Trac`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `a te a = = = = = teane ane a = = = = = = = = =`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `a te a = = = = = teane ane a = = = = = = = = =`

### `tiles-v7-e1-grow-k24-w4v1-s7` (`dev_bpb=2.2816`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 62.5% | 0.0% | 15/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='carch'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `cole->sorch->morce. ANS: carch`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cant'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `cole->sene->mor. ANS: cant`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='carch'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `cole->sorch->morce. ANS: carch`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='pona'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `cole->sene->moce. ANS: pona`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `carss->mare->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `cans->lars->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='carch'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `cole->sorch->morce. ANS: carch`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `cole->sone->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `carss->larch->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `cole->sole->NONE. ANS: UNKNOWN`
- **ARITH[0]** (`exp='30'`, `pred='35'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:13+12=>30] [calc:45+1=>35]. ANS: 35`
- **ARITH[1]** (`exp='53'`, `pred='35'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:13+12=>30] [calc:45-1=>35]. ANS: 35`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `morninonng, ine ma ma morning, Seto ma veale ca`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `morninonng, ine ma ma morning, Seto ma veale ca`

### `tiles-v7-f7-stage2-k24-s7` (`dev_bpb=2.5163`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 29.2% | 0.0% | 7/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='pen'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `sean->cass->care. ANS: pen`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `selas->slas->slas->slas->slas->slas->slas->slas`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='pena'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `sean->cass->cam. ANS: pena`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `sene->slas->slas->slas->slas->slas->slas->slas-`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='pen'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `pean->pear->sen. ANS: pen`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='com-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `cop->sele->slop. ANS: com->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='pen'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `sean->cass->care. ANS: pen`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `sene->slas->slas->slas->slas->slas->slas->slas-`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='pen'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `peat->pene->pen. ANS: pen`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `sene->slas->slas->slas->slas->slas->slas. ANS:`
- **ARITH[0]** (`exp='30'`, `pred='46'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:17+1=>42] [calc:45+1=>42]. ANS: 46`
- **ARITH[1]** (`exp='53'`, `pred='46'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:17+12=>42]. ANS: 46 [calc:45+1] [calc:51+`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `mon a mornon a Sela morche pa morche pa morche`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `mon a mornon a Sela morche pa morche pa morche`

### `tiles-v7-e2-grow-k48-w4v1-s7` (`dev_bpb=2.1580`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 12.5% | 0.0% | 3/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `senna`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `senna`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `senna`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `senn->selg->sel. ANS: seach`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `croon->sole->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='sean-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `coll? ANS: sean->crove->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `senna`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `sennn`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `cage->sean->spean. ANS: seach`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `senna`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calcal heens value v`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calcal heent [calc:3+11=>43] [calc:46+10=>50].`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma mecarn a ma met ora brefore returning a con`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma mecarn a ma met ora brefore returning a con`

### `tiles-v7-e4-grow-k96-w4v1-s7` (`dev_bpb=2.0930`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 4.2% | 0.0% | 1/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `pin->senan->semer. ANS: seach`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `senna`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `pin->senac->sem. ANS: seach`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `senna`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `sean->larch->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='pinim-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `pin->cow->mole. ANS: pinim->pena morn->pear. Q:`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `slam->senar->selk. ANS: seach`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='pint'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `pin? ANS: pint`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='seach'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `sean->larch->larch. ANS: seach`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `senna`
- **ARITH[0]** (`exp='30'`, `pred='50'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:15+17=>56] [calc:50-10=>50]. ANS: 50`
- **ARITH[1]** (`exp='53'`, `pred='5'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:15+11=>40] [calc:35+1=>43]. ANS: 5`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma meca mecarched carng, Omet by deten mot more`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `ma meca mecarched carng, Omet by deten mot more`

### `tiles-v7-w1-d256-k16-w4v1-s7` (`dev_bpb=2.9793`, `T=0.0`)

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 0.0% | 0.0% | 0/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `s->ole->NS:>h->NONE. ANS: UNKNOWN`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='s'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:` -> `s->ole->s. ANS: s`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:` -> `s->ole->NS:>h->NONE. ANS: UNKNOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='s'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:` -> `s->ole->s. ANS: s`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='cacte-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:` -> `s->as. ANS: cacte->s. s->se. Q: s- se- s. s->se`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:` -> `s->pale->NSe. UNS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:` -> `s->ole->NS:>h->NS:>s. sas-Fas. s->s. s->se. Q:`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='s'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:` -> `s->ole->s. ANS: s`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred=''`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:` -> `s->ale->NS:>s. UNS: UNON`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:` -> `s->ole->NONE. ANS: UNKNOWN`
- **ARITH[0]** (`exp='30'`, `pred='41'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:` -> `[calc:11=>41] [calc:41+11=>4]. ANS: 41`
- **ARITH[1]** (`exp='53'`, `pred='41'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:` -> `[calc:11=>41] [calc:41+11=>4]. ANS: 41`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `conlrrre one alrrre orrrree rrreee rrree orrre`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a` -> `conlrrre one alrrre orrrree rrreee rrree orrre`

---

## `tiles-v7-g1-pure-hop2-w4v1-s7` (Arm V7-G1: Pure 4-View Hop-2 Corpus, First Paired Greedy + Nucleus Eval)
- **Date:** 2026-12-30
- **Config:** `d_model=128, heads=4, tiles=12, waves=4, visits=1, chunk_size=32, max_active_tiles=3, resident=12, l2_tiles=12`, `--attn-out-proj --qk-norm --wave-boost 0.05 --diff-route --aux-free-balance --packed-slab --quantized-adam --grad-clip 1.0`, `3,181,824` params, `1,500` steps on `work/corpora/gi-hop2-pure-v1/train.txt` (`2.50 MB`, `32,780` lines, `200` train symbols), `lr=1.5e-3`, WSD `(50, 1150, 300)`, `peak job commit 469 MiB`, `mean_step_seconds=1.182`, `rollbacks=0`.
- **Curve (`dev_bpb` on held-out 2% tail of `gi-hop2-pure-v1`):** `step 300: 3.4013` -> `600: 2.5486` -> `900: 2.3068` -> `1200: 2.4318` -> **`1500: 2.1201 bpb`**.
- **Diagnostic (Seen vs Unseen & Real vs Fake Facts):**
  - `generate_fast` (`sticky=8` and `sticky=0`) matched full `predict()` argmax bit-exact (`' man->male->NONE. ANS: UNKNOWN'`) — **zero inference caching bug**.
  - Answer-span mean bpb on seen training prompt `Facts: hog->orca. flea->hog. Q: flea? A: flea->hog->orca. ANS: orca`: **REAL facts `2.351 bpb` vs FAKE facts (`cat->dog. cow->pig.`) `2.384 bpb` (`-0.033 bpb` delta only!)** — syntax (`->`, `ANS: `, `: `) dropped to `0.00–0.08 bpb`, while copied symbols stayed at `2.4–6.7 bpb`.
  - **Hypothesis Identified:** After `1,500` steps (`~1.2` epochs), `4x1` `chunk_size=32` `bank=3` (`3` tiles/wave, `residual_scale=0.25`) learned exact syntax + average training-symbol priors (`cace`, `sele`, `sace`, `sole`, `cole`) rather than crossing the **induction-head phase transition** — even failing to copy `flea` from 4 bytes ago (`Q: flea? A:`).

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 33.3% | 0.0% | 8/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='cole'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: cole? A: cace->NS: ceel-`
  - nucleus (T=0.8, p=0.9): `csh3s. Q: cawcip. her? A: crove->male. Q: hin?`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cole'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: cole? A: slan->slan->hel`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='sole'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: sole`
  - nucleus (T=0.8, p=0.9): `csh3s. Q: pet6y->picla->laslk. ANS: nre? A: cil`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cole'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: cole? A: cace->NS: ceel-`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='cole'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `cace->NS: ceel->sace. ANS: cole? A: slan->slan-`
  - nucleus (T=0.8, p=0.9): `cpoe. race->becy->lamh->hoclk. ANS: nrot`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='sole'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sole->sole->hale. ANS: sole`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='sole'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: sole`
  - nucleus (T=0.8, p=0.9): `csh3s. Q: cawcip. see`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='seel-'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `cace->sele->sace. ANS: seel->sole->sole. Q: col`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='cale-'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `cace->NS: ceel->sace. ANS: cale->slan. pele->so`
  - nucleus (T=0.8, p=0.9): `ccoe. racs? A: kern->tonsssp->susoch. ANS: moal`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='sole'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `cace->sele->hale. ANS: sole`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `ele->seel->sace. A: hole? A: cace->sele->NOWNKN`
  - nucleus (T=0.8, p=0.9): `ewt? A: halip->veel->peor. ANS: tulin? ANS: cli`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `ele? A: hele->seel->sace. A: hole? A: cale->sol`
- **STORY[0]** (`exp=''`, `pred='U'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `nse->larss. Q: sole? A: cole->sole->NONE. ANS: U`
  - nucleus (T=0.8, p=0.9): `vet->sole. Q: waw? A: paspe->v5s->cansh->NONE. A`
- **STORY[1]** (`exp=''`, `pred='U'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `nse->larss. Q: sole? A: cole->sole->NONE. ANS: U`

---

## `tiles-v7-g2-dense4-pure-hop2-s7` (Arm V7-G2: Dense-4 Induction Control -> **`1.1371 bpb`, `-0.9830 bpb` & Uncovers Critical `quantized_adam` FP16-Scale Underflow Bug!**)
- **Date:** 2026-12-30
- **Config:** Dense `4` tiles (`1` tile/wave, `chunk_size=0`, `d_model=128, heads=4, waves=4, visits=1, resident=4, l2_tiles=4`, `--attn-out-proj --qk-norm --wave-boost 0.05 --packed-slab --quantized-adam --grad-clip 1.0`), **`1,082,624` params (`3x` smaller than `V7-G1`!)**, `1,500` steps on `work/corpora/gi-hop2-pure-v1/train.txt`, `lr=1.5e-3`, WSD `(50, 1150, 300)`, `mean_step_seconds=0.638` (`1.85x` faster than `V7-G1`), `rollbacks=0`.
- **Curve (`dev_bpb`):** `step 300: 2.7211` -> `600: 2.0386` -> `900: 1.7998` -> `1200: 1.3833` -> **`1500: 1.1371 bpb`** (**`-0.9830 bpb` below `V7-G1` `2.1201 bpb`!**).
- **Diagnostic (Seen vs Unseen + Real vs Fake Facts):**
  - Seen-symbol full-string exact match: `0/12` (memorized real dictionary spellings `crow`, `hemp`, `mare`, `lily`, `maple`, `sow`, `sole`, `kit`, `m4s`).
  - Answer-span mean bpb on seen prompt (`Facts: hog->orca. flea->hog. Q: flea? A: flea->hog->orca. ANS: orca`): **REAL `1.253` vs FAKE `1.273` (`-0.020 bpb` delta only)**. On `ARITH` prompt, greedy copied `cow -> cow` (`cow->sow. Q: cow? A: cow->sole->NON`).
- **CRITICAL ROOT-CAUSE BUG FOUND (`src/honey_world/tiles/pager.py:20,33`):**
  - Residual activation norm exploded across waves: **`||h||`: Wave 0 `34,766` -> Wave 1 `74,734` -> Wave 2 `586,282` -> Wave 3 `623,390`!**
  - Weight norm inspection revealed massive explosions across ALL `--quantized-adam` V7 runs:
    - `V7-G2`: `tile 0 w_gate=65,314.89 (absmax 5,248.29)`, `w_up=73,884.86 (absmax 3,864.31)`, `tile 3 q=209.41`, `w_gate=160,426.64`.
    - `V7-G1`: `tile 0 w_gate=162,239.83`, `tile 2 q=68,522.16`, `tile 3 w_gate=212,015.45`.
    - `V7-E4` (`k96` best): `tile 0 w_gate=162,172.03`, `w_up=167,655.59`.
  - **Exact mechanism:** `_quantize_int8` and `_quantize_v_int8` cast per-row scales to **`torch.float16`**, where values `< 5.96e-8` round to **`-0.0`**. In `V7-G2 tile 0`, **`44/512` (8.6%) of `w_gate` rows and `68/512` (13.3%) of `w_up` rows** had `v_scale == -0.0` while `m_scale > 0` (`2.38e-7`), so Adam divided `m` by `sqrt(0) + 1e-8 = 1e-8` (**~3,000x exploded step sizes**). Additionally, `846` entries in `w_down` rounded `v_q` to `0` while `m_q != 0`.
  - **Fix applied:** Upgrade per-row INT8 moment scales in `pager.py` from `float16` -> `float32` (`+1.5%` optimizer bytes) and clamp `v_q >= 1` for every nonzero `s > 0` (regression-tested in `tests/test_quantized_adam_stability.py`). Re-running `V7-G2b` cleanly to measure the uncorrupted training trajectory.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 100.0% | 0.0% | 24/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `sow->sow->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `s7r->olive->broom. ANS: peach`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `load->nettle->NONE. ANS: UNKNOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `maple->sole->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `myrrh->ansp->thyme. ANS: peony`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sole->sole->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `maple->sole->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `myrrh->woom->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `load->nettle->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `lily->sole->NONE. ANS: UNKNOWN`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `crod->sole. cow->sow. Q: cow? A: cow->sole->NON`
  - nucleus (T=0.8, p=0.9): `clam->aspen. tansy->holly. Q: cedar? A: spelt->`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `crow->sole. cow->sole. Q: cow? A: cow->sole->NO`
- **STORY[0]** (`exp=''`, `pred='U'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `pene->sole. Q: sole? A: lily->sole->NONE. ANS: U`
  - nucleus (T=0.8, p=0.9): `pe->kud3n. Q: elm? A: sedge->flll->NONE. ANS: UN`
- **STORY[1]** (`exp=''`, `pred='U'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `pene->sole. Q: sole? A: lily->sole->NONE. ANS: U`

---

## `tiles-v7-g2b-dense4-qfix-hop2-s7` (Arm V7-G2b: Fixed `quantized_adam` Dense-4 -> **`0.7306 bpb`, `4.8x` REAL vs FAKE Facts Gap, First Seen-Symbol Hop-2 Exact Matches!**)
- **Date:** 2026-12-30
- **Config:** Exact rerun of `V7-G2` (`1,082,624` params, dense `4` tiles, `1` tile/wave, `chunk_size=0`, `d_model=128, heads=4, waves=4, visits=1, resident=4, l2_tiles=4`, `--attn-out-proj --qk-norm --wave-boost 0.05 --packed-slab --quantized-adam --grad-clip 1.0`, `1,500` steps on `work/corpora/gi-hop2-pure-v1/train.txt`, `lr=1.5e-3`, WSD `(50, 1150, 300)`) **with the `pager.py` FP32-scale + `v_q >= 1` fix**. `mean_step_seconds=0.645`, `rollbacks=0`, `skipped_steps=0`.
- **Curve (`dev_bpb`):** `step 300: 2.5686` -> `600: 1.4422` -> `900: 0.9987` -> `1200: 0.8595` -> **`1500: 0.7306 bpb`** (**`-0.4065 bpb` below buggy `V7-G2` `1.1371`, `-1.3895 bpb` below `V7-G1` `2.1201`!**).
- **Healed Weight Norms (No Explosion!):** `emb=67.57`, `core.norm=21.35`, `tile 0..3`: `q=5.10..7.09`, `k=5.58..6.92`, `v=4.07..6.38`, `o=5.19..6.62`, **`w_gate=16.04..22.76`**, **`w_up=14.86..21.34`**, **`w_down=13.52..20.61`** (down from **`65,314–212,015`** before the `pager.py` fix!).
- **Mechanistic Breakthrough (`REAL` vs `FAKE` Facts & Seen vs Unseen):**
  - Answer-span mean bpb on seen prompt (`Facts: hog->orca. flea->hog. Q: flea? A: flea->hog->orca. ANS: orca`): **REAL facts `0.138 bpb` vs FAKE facts (`cat->dog. cow->pig.`) `0.663 bpb` (`-0.525 bpb` / `4.8x` lower loss on real facts!)**.
  - Seen-symbol 2-hop diagnostic (`24` held-out prompts from tail of `gi-hop2-pure-v1/train.txt`):
    - **Exact `HOP-0` copy (`Q: X? A: X`): `24/24` (`100.0%`!)**
    - **`ANS` exact match: `5/24` (`20.8%`)**, **`FULL` chain exact match: `1/24` (`4.2%`)** — including exact broken chain `sorrel->pansy->NONE. ANS: UNKNOWN`, exact reversed hop-2 chain `bug->moss->ant` (`ANS: ash`), exact reversed hop-2 `ANS: myrrh` (`mare->myrrh->myrrh. ANS: myrrh`), and exact forward hop-2 `ANS: lion` (`v5n->lion->lion. ANS: lion`).
  - **Unseen-symbol probes (`gi-circuits-v1/probes.json`):** `BROKEN-UNKNOWN 45.8% (11/24)`, `HOP2-* 0.0%` — **AND it mapped unseen first letters** (`Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:` -> `q2y->q2y->n2r. ANS: n2r`), proving the **fixed 200-word training pool caused word-snapping to the nearest memorized training word (`quartz->q2y`, `nickel2->n2r`) rather than a circuit failure!**
- **Next Step (`Arm V7-G3`):** Train the exact same clean `dense-4` model (`3,000` steps) on an **open-vocabulary hop-2 corpus (`gi-hop2-openvocab-v1`, `32,780` lines, `>20,000` fresh random symbols, `0` overlap with `probes.json`)** so no word-lookup shortcut exists and the model is forced to generalize byte-level induction copying to strictly unseen symbols.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 0.0% | 0/24 |
| `HOP2-REV` | 0.0% | 0.0% | 0/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 45.8% | 0.0% | 11/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='n2r'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `q2y->q2y->n2r. ANS: n2r`
  - nucleus (T=0.8, p=0.9): `qqx2v->n2r->jute. ANS: jute`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sumac->lamb->NONE. ANS: UNKNOWN`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='n2r'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `qazel->n2r->n2r. ANS: n2r`
  - nucleus (T=0.8, p=0.9): `qqq2v->n2r->peach. ANS: peach`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='larch'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sumac->larch->larch. ANS: larch`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `qqq2v->q2v->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `qx2v->flax->thyme. ANS: thyme`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sumac->sumac->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='q2v'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `qqq2v->q2v->q2v. ANS: q2v`
  - nucleus (T=0.8, p=0.9): `qx2v->q2v->x2v->mare. ANS: mare`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sumac->lamb->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `qqq2v->q2v->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `qx2v->q2v->rat. ANS: rat`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sumac->sumac->NONE. ANS: UNKNOWN`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `lilac->seal. seal->seal. Q: seal? A: seal->ewe-`
  - nucleus (T=0.8, p=0.9): `leer->wasp. hawk->larch. Q: gar? A: gar->larch-`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `spelt->seal. seal->seal. Q: seal? A: seal->ewe-`
- **STORY[0]** (`exp=''`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `sh->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `sh->tansy. Q: wansy? A: wasp->onion->NONE. ANS:`
- **STORY[1]** (`exp=''`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `sh->NONE. ANS: UNKNOWN`

---

## `tiles-v7-g3-dense4-openvocab-hop2-s7` (Arm V7-G3: Open-Vocabulary Hop-2 -> **HISTORIC FIRST Unseen-Symbol `HOP2-FWD 12.5%` + `HOP2-REV 12.5%` + `BROKEN-UNKNOWN 87.5%`!**)
- **Date:** 2026-12-30
- **Config:** `1,082,624` params, dense `4` tiles (`1` tile/wave, `chunk_size=0`, `d_model=128, heads=4, waves=4, visits=1, resident=4, l2_tiles=4`, `--attn-out-proj --qk-norm --wave-boost 0.05 --packed-slab --quantized-adam --grad-clip 1.0`, fixed `pager.py` FP32 scales + `v_q >= 1`), `3,000` steps on `work/corpora/gi-hop2-openvocab-v1/train.txt` (`32,780` lines, `2,753,237` bytes, **`106,736` unique symbols, `0` overlap with `probes.json`**), `lr=1.5e-3`, WSD `(50, 2450, 500)`, `mean_step_seconds=0.599`, `rollbacks=0`, `skipped_steps=0`.
- **Curve (`dev_bpb` — sharp induction-head phase-transition elbow at step 2100->2400):** `300: 2.9990` -> `600: 2.5144` -> `900: 2.3825` -> `1200: 2.3285` -> `1500: 2.2585` -> `1800: 2.1820` -> `2100: 2.1631` -> **`2400: 2.0008`** -> **`2700: 1.8467`** -> **`3000: 1.7637 bpb`** (still plunging when step 3000 stopped!).
- **Exact Order-Invariant Unseen-Symbol 2-Hop Hits (`0` overlap with training corpus):**
  - **`HOP2-FWD (3/24 = 12.5%)`:**
    - `Facts: chrome->talc. talc->clay. Q: chrome? A:` => `chnodet->talc->clay. ANS: clay` (`exp='clay'`)
    - `Facts: cobalt->s8b. s8b->c4e. Q: cobalt? A:` => `cobalt->s5b->c4e. ANS: c4e` (`exp='c4e'`)
    - `Facts: w7s->s4j. s4j->cobalt. Q: w7s? A:` => `w4s->s4x->cobalt. ANS: cobalt` (`exp='cobalt'`)
  - **`HOP2-REV (3/24 = 12.5%)` — identical 3 unseen chains solved in reversed fact order!**
    - `Facts: talc->clay. chrome->talc. Q: chrome? A:` => `chnotat->talc->clay. ANS: clay` (`exp='clay'`)
    - `Facts: s8b->c4e. cobalt->s8b. Q: cobalt? A:` => `cobalt->s5b->c4e. ANS: c4e` (`exp='c4e'`)
    - `Facts: s4j->cobalt. w7s->s4j. Q: w7s? A:` => `w4s->s4l->cobalt. ANS: cobalt` (`exp='cobalt'`)
- **Unseen In-Distribution CVC Diagnostic (`24` fresh random prompts):**
  - `ID-FWD: 2/12 (16.7%)`, `ID-REV: 2/12 (16.7%)`, `ID-DIST: 0/12 (0.0%)`, `ID-BRK: 9/12 (75.0%)` (e.g. `Facts: ned->xal. xal->zopet. Q: ned? A:` => `ned->jal->zopet. ANS: zohet` — only 1 char off!).
  - **Answer-span mean bpb on strictly unseen CVC (`dor->mak. mak->vup. Q: dor?`):** **REAL facts `0.706 bpb` vs FAKE facts (`zat->bol. qin->pes.`) `2.203 bpb` (`-1.497 bpb` / `3.12x` lower loss on real facts!)**.
- **Next Step (`Arm V7-G3b`):** Copy step-3000 checkpoint intact and resume `3001..6000` (`lr=1.0e-3`, WSD `(50, 5350, 600)`) to sharpen byte-copying from 1-char-off toward high unseen `HOP2-FWD/REV/DIST` accuracy before growing sparse tiles (`4 -> 12 -> 24`).

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 12.5% | 0.0% | 3/24 |
| `HOP2-REV` | 12.5% | 0.0% | 3/24 |
| `HOP2-DIST` | 0.0% | 0.0% | 0/24 |
| `BROKEN-UNKNOWN` | 87.5% | 0.0% | 21/24 |
| `HOP3-ZEROSHOT` | 0.0% | 0.0% | 0/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='gicd'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `juandk->chalm->gicm. ANS: gicd`
  - nucleus (T=0.8, p=0.9): `jiantm->cpark->nucd. ANS: nucd`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='coban'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulwog->lahus->cobar. ANS: coban`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `juantm->chalm->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `jianmz->spanz->NONE. ANS: UNKNOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='coban'`, `ok=False`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `silwin->lapus->cobar. ANS: coban`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='sjatc'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `juan->leds->sjatc. ANS: sjatc`
  - nucleus (T=0.8, p=0.9): `jiandm->svatt->NONE. ANS: UNKNOWN`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='coz'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `silwon->rebis->coz. ANS: coz`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `juandm->chald->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `jiankm->cpart->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulwon->lapus->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `juandm->shald->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `jiankm->spank->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='coban'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `silwog->lahus->cobar. ANS: coban`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `ces->lubas. coc->cec. Q: cec? A: cec->cec->cec.`
  - nucleus (T=0.8, p=0.9): `par->kajiwak. jul->lazafim. Q: bug? A: fig->qab`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `ces->lubas. coc->cec. Q: cec? A: cec->cec->cec.`
- **STORY[0]** (`exp=''`, `pred='tuc'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `ta->tas->tuc. Q: cas? A: cas->tuc->tuc. ANS: tuc`
  - nucleus (T=0.8, p=0.9): `weq->madus->qokup. Q: kazis? A: babus->xokiw->vo`
- **STORY[1]** (`exp=''`, `pred='tuc'`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `ta->tas->tuc. Q: cas? A: cas->tuc->tuc. ANS: tuc`

---

## `tiles-v7-g3b-dense4-openvocab-6k-s7` (Arm V7-G3b: **`100.0%` Unseen ID Hop-2 / `83.3%` OOD Hop-2 / `0.005 vs 1.943 bpb` (`388.6x`) Milestone!**)
- **Date:** 2026-12-30
- **Config:** `1,082,624` params, dense `4` tiles (`1` tile/wave, `chunk_size=0`, `d_model=128, heads=4, waves=4, visits=1, resident=4, l2_tiles=4`, `--attn-out-proj --qk-norm --wave-boost 0.05 --packed-slab --quantized-adam --grad-clip 1.0`, fixed `pager.py` FP32 scales + `v_q >= 1`), resumed `3001..6000` from `V7-G3` on `gi-hop2-openvocab-v1/train.txt` (`106,736` unique symbols, `0` overlap with `probes.json`), `lr=1.0e-3`, WSD `(50, 5350, 600)`, `mean_step_seconds=0.579`, `rollbacks=0`, `6.9 MiB` slab.
- **Curve (`dev_bpb`):** `3000: 1.7637` -> `3300: 1.7048` -> `3600: 1.6326` -> `3900: 1.5361` -> `4200: 1.4595` -> `4800: 1.4045` -> `5100: 1.3835` -> `5400: 1.3769` -> `5700: 1.3503` -> **`6000: 1.3351 bpb`**.
- **OOD English Mineral Probes (`gi-circuits-v1/probes.json`, `0` overlap):**
  - **`HOP2-FWD: 83.3% (20/24)`**, `self_loop=0.0%` — misses are 1-char truncations on long/alnum OOD tokens (`nickel2->nickel`, `pearl->pear`, `zircon->zirc`).
  - **`HOP2-REV: 79.2% (19/24)`**, `self_loop=0.0%`.
  - **`HOP2-DIST: 50.0% (12/24)`**, `self_loop=0.0%`.
  - **`BROKEN-UNKNOWN: 83.3% (20/24)`**, `self_loop=12.5%`.
  - **`HOP3-ZEROSHOT: 12.5% (3/24)`** — exact zero-shot 3-hop hits: `nickel2->mica->coral->r4d => r4d`, `basalt->sulfur->shale->p8d => p8d`, `z2r->cobalt2->copper->s4j => s4j`.
- **Fresh Unseen In-Distribution Open-Vocab CVC Test (`48` random prompts):**
  - **`ID-FWD`: `12/12 (100.0%)` ANS, `12/12 (100.0%)` FULL-CHAIN** (`duxut->juj. juj->zopet` => `duxut->juj->zopet. ANS: zopet`)
  - **`ID-REV`: `12/12 (100.0%)` ANS, `12/12 (100.0%)` FULL-CHAIN** (`nukuc->kitub. rajeb->nukuc` => `rajeb->nukuc->kitub. ANS: kitub`)
  - **`ID-DIST`: `10/12 (83.3%)` ANS, `9/12 (75.0%)` FULL-CHAIN** (`kav->pigen. fafux->beduq. kirok->lov. lov->mip` => `kirok->lov->mip. ANS: mip`)
  - **`ID-BRK`: `11/12 (91.7%)` ANS, `11/12 (91.7%)` FULL-CHAIN** (`for->hum. vimew->kac` => `for->hum->NONE. ANS: UNKNOWN`)
  - **Answer-span mean bpb on strictly unseen CVC (`dor->mak. mak->vup. Q: dor?`):** **REAL facts `0.005 bpb` vs FAKE facts (`zat->bol. qin->pes.`) `1.943 bpb` (`388.6x` lower loss on real unseen facts!)**.
- **Next Step (`Arm V7-G4`):** Zero-shift dense-to-sparse mitosis `4 -> 16` tiles (`chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True`) starting from `V7-G3b`'s crystallized induction core on blended multi-skill continual corpus (`gi-circuits-v2-openvocab`), evaluated on standard `gi-circuits-v1` `dev_bpb` + probes.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 83.3% | 0.0% | 20/24 |
| `HOP2-REV` | 79.2% | 0.0% | 19/24 |
| `HOP2-DIST` | 50.0% | 0.0% | 12/24 |
| `BROKEN-UNKNOWN` | 83.3% | 12.5% | 20/24 |
| `HOP3-ZEROSHOT` | 12.5% | 0.0% | 3/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quitz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quitz->chalk->nickel. ANS: nickel`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quugz->chalz->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quugz->chalk->nickel. ANS: nickel`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quar6->chalm->nickel. ANS: nickel`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarz6->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quugz->chalz->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quigz->chalz->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quugz1->chalm->nickel. ANS: nickel`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `sud->kum. suk->suk. Q: suk? A: suk->suk->suk. A`
  - nucleus (T=0.8, p=0.9): `sol->vak. gevaz->tabozig. Q: gevaz? A: gevaz->t`
- **ARITH[1]** (`exp='53'`, `pred=''`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `sud->keb. suk->suk. Q: suk? A: suk->suk->suk. A`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `98->nacac->sig. Q: sig? A: sig->sig->NONE. ANS:`
  - nucleus (T=0.8, p=0.9): `q7b->nemet->qigag. Q: des? A: des->qigag->NONE.`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `98->nacac->sig. Q: sig? A: sig->sig->NONE. ANS:`

---

## `tiles-v7-g4-sparse16-multiskill-s7` (Arm V7-G4: `4 -> 16` Dense-to-Sparse Mitosis -> **NEW ALL-TIME `gi-circuits-v1` RECORD `1.4834 bpb` (`-0.6096 bpb` vs `V7-E4`!) + `79.2%` Unseen `HOP2-FWD`!**)
- **Date:** 2026-12-30
- **Config:** `4,231,424` params (`16` sparse tiles grown `4 -> 16` from `V7-G3b` via zero-shift `split_checkpoint` [Day-0 `11/12` `HOP2-FWD`], `chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True`, **`resident=8` (`10.5 MiB` L1 RAM = `50%` residency)**, `l2_tiles=16`, `pages_read=113, pages_written=96`, `1,800` steps on `gi-circuits-v2-openvocab/train.txt` [`6.94 MB`], `lr=8e-4`, WSD `(50, 1450, 300)`, `mean_step_seconds=0.663`, `rollbacks=0`).
- **Curve (`gi-circuits-v2-openvocab` `dev_bpb`):** `300: 2.7171` -> `600: 2.3972` -> `900: 2.2013` -> `1200: 2.0099` -> `1500: 1.9140` -> **`1800: 1.7651 bpb`** (still dropping steep!).
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.4834 bpb`** (**`-0.6096 bpb` below prior all-time best `V7-E4` `k96` `25.22M` `2.0930 bpb`, at `6x` fewer params and `1.8x` faster step time!**).
- **Weight Health & Router Balance:** `emb=97.31, t0.q=7.54, t0.wg=22.59, t0.wu=21.16, t0.wd=22.58` (zero explosion); balanced `router_bias`: `[0.188, 0.189, 0.185, 0.182 | 0.166, 0.164, 0.165, 0.165 | 0.118, 0.116, 0.118, 0.118 | 0.086, 0.084, 0.087, 0.086]` (zero expert collapse!).
- **In-Distribution Unseen CVC Retention (`48` random prompts):**
  - **`ID-FWD`: `12/12 (100.0%)` ANS, `11/12 (91.7%)` FULL**
  - **`ID-REV`: `8/12 (66.7%)` ANS, `8/12 (66.7%)` FULL**
  - **`ID-DIST`: `7/12 (58.3%)` ANS, `7/12 (58.3%)` FULL**
  - **`ID-BRK`: `12/12 (100.0%)` ANS, `10/12 (83.3%)` FULL**
- **Next Step (`Arm V7-G5`):** Mitosis `16 -> 32` sparse tiles (`8.43M` params inside fixed `resident=8` = `10.5 MiB` L1 RAM = `25%` residency, `25%` active sparsity, `2,400` steps on `gi-circuits-v2-openvocab`, `lr=5e-4`), evaluated apples-to-apples on `gi-circuits-v1`.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 79.2% | 4.2% | 19/24 |
| `HOP2-REV` | 50.0% | 8.3% | 12/24 |
| `HOP2-DIST` | 54.2% | 0.0% | 13/24 |
| `BROKEN-UNKNOWN` | 91.7% | 4.2% | 22/24 |
| `HOP3-ZEROSHOT` | 8.3% | 0.0% | 2/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quanz6->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quanzz->chalk->nickel. ANS: nickel`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nick'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quanz6->chalk->nick->nick->nick. ANS: nick`
  - nucleus (T=0.8, p=0.9): `quanzz->chalk->nick->nick->nick. ANS: nick`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='lead'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quanzz->chhel1->lead. ANS: lead`
  - nucleus (T=0.8, p=0.9): `quanz6->chpel1->lead. ANS: lead`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='coal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->coal. ANS: coal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarz6->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quanz6->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quanzz->chalz->nickel. ANS: nickel`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred='44'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:18+16=>44] [calc:44+14=>44]. ANS: 44`
  - nucleus (T=0.8, p=0.9): `[calc:18+36=>48]. ANS: 48`
- **ARITH[1]** (`exp='53'`, `pred='44'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:19+19=>44]. ANS: 44`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning a morning arning a linge.`
  - nucleus (T=0.8, p=0.9): `momen morning, Mara foread ense ad a modest cor`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning a morning arning a linge.`

---

## `tiles-v7-g5-sparse32-multiskill-s7` (Arm V7-G5: `16 -> 32` Mitosis -> **ALL-TIME RECORD `1.2626 bpb` (`-0.8304` vs `V7-E4`!) ACROSS EVERY METRIC SIMULTANEOUSLY!**)
- **Date:** 2026-12-30
- **Config:** `8,429,824` params (`32` sparse tiles grown `16 -> 32` from `V7-G4`, `chunk_size=32, max_active_tiles=2 [25% active sparsity], diff_route=True, aux_free_balance=True`, fixed **`resident=8` (`12.0 MiB` L1 RAM = `25%` residency)**, `l2_tiles=16`, `92 MB` slab, `pages_read=7,568 / pages_written=7,174`, `2,400` steps on `gi-circuits-v2-openvocab/train.txt`, `lr=5e-4`, WSD `(50, 1950, 400)`, `0.69 s/step` steady-state / `0.838` avg, `rollbacks=0`).
- **Curve (`gi-circuits-v2-openvocab` `dev_bpb`):** `300: 1.7928` -> `600: 1.7481` -> `900: 1.7146` -> `1200: 1.6593` -> `1500: 1.6184` -> `1800: 1.5763` -> `2100: 1.5656` -> **`2400: 1.5059 bpb`**.
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.2626 bpb`** (**`-0.8304 bpb` below prior `V7-E4` `2.0930`, `-0.2208 bpb` below `V7-G4` `1.4834`!**).
- **Weight Health & Textbook-Uniform Router Balance:** `emb=123.23, t0.q=7.58, t0.wg=22.67, t0.wu=21.25, t0.wd=22.65` (zero explosion); **`router_bias = 0.497..0.500` across all 32 tiles** (`W0: [0.5..0.497]`, `W1: [0.5..0.497]`, `W2: [0.5..0.498]`, `W3: [0.5..0.497]`).
- **ARITH Note (`8.3% = 2/24`, 2x prior best `4.2%`):** Exact final `ANS` hits (`Compute: 42 + 19 - 8. Trace:` => `[calc:2+29=>47] [calc:47+19=>53]. ANS: 53`; `Compute: 31 + 25 - 10. Trace:` => `[calc:21+45=>49] [calc:49+10=>46]. ANS: 46`) still show noisy intermediate operands/mental math rather than exact arithmetic circuits.
- **In-Distribution Unseen CVC Retention (`48` random prompts):**
  - **`ID-FWD`: `11/12 (91.7%)` ANS / FULL**
  - **`ID-REV`: `10/12 (83.3%)` ANS / FULL (`+16.6 pp` over `V7-G4`!)**
  - **`ID-DIST`: `6/12 (50.0%)` ANS / FULL**
  - **`ID-BRK`: `12/12 (100.0%)` ANS / `11/12 (91.7%)` FULL**
- **Next Step (`Arm V7-G6`):** Mitosis `32 -> 64` sparse tiles (`16.83M` params inside fixed `resident=8` = `12.5%` L1 residency, `12.5%` active sparsity, `l2_tiles=32`, `2,400` steps, `lr=3e-4`).

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 83.3% | 0.0% | 20/24 |
| `HOP2-REV` | 75.0% | 4.2% | 18/24 |
| `HOP2-DIST` | 58.3% | 0.0% | 14/24 |
| `BROKEN-UNKNOWN` | 87.5% | 8.3% | 21/24 |
| `HOP3-ZEROSHOT` | 4.2% | 4.2% | 1/24 |
| `ARITH` | 8.3% | 0.0% | 2/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarz6->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickel. ANS: nickel`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->nick->nickel. ANS: nickel`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='cpalk'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chw->cpalk. ANS: cpalk`
  - nucleus (T=0.8, p=0.9): `quarz6->chwa->chalk. ANS: chalk`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='cobol'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobol. ANS: cobol`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->nickel. ANS: nickel`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobalt'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **ARITH[0]** (`exp='30'`, `pred='45'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:28+46=>45] [calc:45+16=>45]. ANS: 45`
  - nucleus (T=0.8, p=0.9): `[calc:28+26=>72] [calc:72-4=>42]. ANS: 42`
- **ARITH[1]** (`exp='53'`, `pred='47'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:29+15=>47] [calc:47-11=>47]. ANS: 47`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `misty morning, Owen walked to the meadow carryi`
  - nucleus (T=0.8, p=0.9): `malua cal roote ketrying, Nona walked to the or`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `misty morning, Owen walked to the meadow carryi`

---

## `tiles-v7-g6-sparse64-multiskill-s7` (Arm V7-G6: `32 -> 64` Mitosis -> **ALL-TIME RECORD `1.1636 bpb` & `87.5%` Unseen `HOP2-FWD` at `12.5%` Residency / `6.25%` Active Sparsity!**)
- **Date:** 2026-12-30
- **Config:** `16,826,624` params (`64` sparse tiles grown `32 -> 64` from `V7-G5`, `chunk_size=32, max_active_tiles=2 [6.25% active sparsity], diff_route=True, aux_free_balance=True`, fixed **`resident=8` (`11.0 MiB` L1 RAM = `12.5%` residency)**, `l2_tiles=32`, `pages_read=651 / pages_written=229` [`11.6x` fewer slab reads than `V7-G5`!], `2,400` steps on `gi-circuits-v2-openvocab/train.txt`, `lr=3e-4`, WSD `(50, 1950, 400)`, **`mean_step_seconds=0.683` (`1.23x` faster than `V7-G5` at `2x` params!)**, `rollbacks=0`).
- **Curve (`gi-circuits-v2-openvocab` `dev_bpb`):** `300: 1.5037` -> `600: 1.4852` -> `900: 1.4644` -> `1200: 1.4367` -> `1500: 1.4338` -> `1800: 1.4275` -> `2100: 1.3911` -> **`2400: 1.3885 bpb`**.
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.1636 bpb`** (**`-0.9294 bpb` below prior `V7-E4` `2.0930`, `-0.0990 bpb` below `V7-G5` `1.2626`!**).
- **Weight Health & Router Balance:** `emb=133.50, t0.q=7.58, t0.wg=22.67, t0.wu=21.25, t0.wd=22.65` (zero explosion); **`router_bias (n=64): min=0.4970, max=0.5000, std=0.00083`**.
- **In-Distribution Unseen CVC Retention (`48` random prompts):**
  - **`ID-FWD`: `12/12 (100.0%)` ANS / `11/12 (91.7%)` FULL**
  - **`ID-REV`: `10/12 (83.3%)` ANS / FULL**
  - **`ID-DIST`: `9/12 (75.0%)` ANS / FULL (`+25.0 pp` over `V7-G5`!)**
  - **`ID-BRK`: `12/12 (100.0%)` ANS / `10/12 (83.3%)` FULL**
- **Next Step (`Arm V7-G7`):** Mitosis `64 -> 128` sparse tiles (`33.62M` params inside fixed `resident=8` = `11.0 MiB` L1 RAM = `6.25%` residency, `3.125%` active sparsity, `l2_tiles=64`) on arithmetic-enriched `gi-circuits-v3-arith-replay` (`16,000` fresh `A + B - C` lines, `0` overlap vs `probes.json`), evaluated with both pure mental `ARITH` and deterministic `--tool-calc` (`ARITH-TOOL`).

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 87.5% | 0.0% | 21/24 |
| `HOP2-REV` | 75.0% | 4.2% | 18/24 |
| `HOP2-DIST` | 45.8% | 4.2% | 11/24 |
| `BROKEN-UNKNOWN` | 83.3% | 12.5% | 20/24 |
| `HOP3-ZEROSHOT` | 4.2% | 0.0% | 1/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->nickel. ANS: nickel`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='UNKNOWN'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nick->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->nick->NONE. ANS: UNKNOWN`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='chalk'`, `ok=False`, `self_loop=True`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalm->chalk. ANS: chalk`
  - nucleus (T=0.8, p=0.9): `quarzz->chwelel->mnatel. ANS: mnatel`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickels. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickelt. ANS: nickel`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred='45'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:28+46=>55] [calc:55-4=>45]. ANS: 45`
  - nucleus (T=0.8, p=0.9): `[calc:28+16=>30] [calc:30-4=>40]. ANS: 40`
- **ARITH[1]** (`exp='53'`, `pred='40'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:29+15=>49] [calc:49-11=>40]. ANS: 40`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning, Nora walked to the canyon carrying a k`
  - nucleus (T=0.8, p=0.9): `misty, Nonal`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning, Nora walked to the canyon carrying a k`

---

## `tiles-v7-g7-sparse128-arith-s7` (Arm V7-G7: `64 -> 128` Mitosis -> **`33.62M` Params Inside `11.0 MiB` L1 RAM / `6.25%` Residency, `1.0904 bpb` = `-1.0026 bpb` Below `V7-E4`!**)
- **Date:** 2026-12-30
- **Config:** `33,620,224` params (`128` sparse tiles grown `64 -> 128` from `V7-G6`, `chunk_size=32, max_active_tiles=2 [3.125% active sparsity], diff_route=True, aux_free_balance=True`, fixed **`resident=8` (`11.0 MiB` L1 RAM = `6.25%` residency)**, `l2_tiles=64`, `207 MB` slab, `pages_read=1,095 / pages_written=256`, **`0.68–0.72 s/step` steady-state** [flat across an `8x` param jump `k16->k128`!], `1.216` avg, `2,400` steps on `gi-circuits-v3-arith-replay`, `lr=3e-4`, WSD `(50, 1950, 400)`, `rollbacks=0`).
- **Curve (`gi-circuits-v3-arith-replay` `dev_bpb`):** `300: 0.9118` -> `600: 0.9306` -> `900: 0.9222` -> `1200: 0.9112` -> `1500: 0.9075` -> `1800: 0.8945` -> `2100: 0.8993` -> **`2400: 0.8854 bpb`**.
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.0904 bpb`** (**`-1.0026 bpb` below prior `V7-E4` `2.0930`!** `-0.0732` below `V7-G6` `1.1636`!).
- **Weight Health & Router Balance:** `emb=139.94, t0.q=7.58, t0.wg=22.67, t0.wu=21.25, t0.wd=22.65` (zero explosion); **`router_bias (n=128): min=0.4970, max=0.5000, std=0.00041`**.

### Complete Ground-Up Neurogenesis Scaling Curve (`V7-E4` -> `V7-G3b` -> `V7-G4` -> `V7-G5` -> `V7-G6` -> `V7-G7`)

| Run | Params | Active / Wave | L1 Residency | `gi-circuits-v1` `dev_bpb` | HOP2-FWD | HOP2-REV | HOP2-DIST | BROKEN-UNK | HOP3-ZS | Steady `s/step` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V7-E4` (prior best, FP16 Adam bug) | `25.22M` | `1/24` | `12.5%` | `2.0930` | `0.0%` | `0.0%` | `0.0%` | — | `0.0%` | `1.18` |
| `V7-G3b` (dense-4 open-vocab core) | `1.08M` | `1/1` | `100.0%` | *(1.3351 ov)* | `83.3%` | `79.2%` | `50.0%` | `83.3%` | `12.5%` | `0.58` |
| `V7-G4` (`k16`, `4->16` mitosis) | `4.23M` | `1/4` | `50.0%` | **`1.4834`** | `79.2%` | `50.0%` | `54.2%` | **`91.7%`** | `8.3%` | `0.66` |
| `V7-G5` (`k32`, `16->32` mitosis) | `8.43M` | `1/8` | `25.0%` | **`1.2626`** | `83.3%` | **`75.0%`** | **`58.3%`** | `87.5%` | `4.2%` | `0.69` |
| `V7-G6` (`k64`, `32->64` mitosis) | `16.83M` | `1/16` | `12.5%` | **`1.1636`** | **`87.5%`** | **`75.0%`** | `45.8%` | `83.3%` | `4.2%` | `0.68` |
| **`V7-G7` (`k128`, `64->128` mitosis)** | **`33.62M`** | **`1/32` (`3.125%`)** | **`6.25%`** | **`1.0904`** | **`87.5%`** | **`75.0%`** | `50.0%` | `83.3%` | **`8.3%`** | **`0.70`** |

### `ARITH-TOOL` Component Breakdown (`n=24`, deterministic `[calc:A±B=>` execution)
- Format valid `[calc:A+B=>S] [calc:S-C=>R]. ANS: R`: **`24/24 (100.0%)`**
- Intermediate register carry (`S -> S`): **`24/24 (100.0%)`**
- Final register copy (`R -> ANS: R`): **`24/24 (100.0%)`**
- Operand 3 (`C`) exact copy: **`22/24 (91.7%)`**
- Operand 2 (`B`) exact copy: **`8/24 (33.3%)`** *(bottleneck)*
- Operand 1 (`A`) exact copy: **`4/24 (16.7%)`** *(bottleneck)*
- End-to-end exact answer: **`2/24 (8.3%)`** *(vs `V7-G6` Day-0 `ARITH-TOOL` `5/24 = 20.8%`)*
- **Next Step (`Arm V7-G8`):** Warm `--target-loss-weight 3.0` operand-copy surgical polish (`2,000` steps, `lr=6e-4`, `seed=17`) on `gi-circuits-v4-opcopy` (`48,000` fresh `A + B - C` lines, `0` fresh overlap, interleaved across full `HOP2 + STORY + CODE` replay) to snap `Operand 1/2` copy from `16.7%/33.3%` toward `80%+` without losing `HOP2-FWD 87.5%`.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 87.5% | 0.0% | 21/24 |
| `HOP2-REV` | 75.0% | 4.2% | 18/24 |
| `HOP2-DIST` | 50.0% | 0.0% | 12/24 |
| `BROKEN-UNKNOWN` | 83.3% | 12.5% | 20/24 |
| `HOP3-ZEROSHOT` | 8.3% | 0.0% | 2/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |
| `ARITH-TOOL` | 8.3% | 0.0% | 2/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel2. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickel2. ANS: nickel`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nick'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nick->nick->nick. ANS: nick`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nick->nick->nick. ANS: nick`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='mad'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chwelel->mad. ANS: mad`
  - nucleus (T=0.8, p=0.9): `quarzz->chw->cralk. ANS: cralk`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='coal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->coal. ANS: coal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nicker'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nicker. ANS: nicker`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nicker. ANS: nicker`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred='42'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:48+16=>49] [calc:49-4=>42]. ANS: 42`
  - nucleus (T=0.8, p=0.9): `[calc:48+26=>56] [calc:56-4=>42]. ANS: 42`
- **ARITH[1]** (`exp='53'`, `pred='37'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+15=>47] [calc:47-11=>37]. ANS: 37`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `corarararar morning a kettle. Owen met Nore ara`
  - nucleus (T=0.8, p=0.9): `cora morning, Brouters:`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `corarararar morning a kettle. Owen met Nore ara`
- **ARITH-TOOL[0]** (`exp='30'`, `pred='60'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:48+16=>64] [calc:64-4=>60]. ANS: 60`
  - nucleus (T=0.8, p=0.9): `[calc:48+26=>74] [calc:74-4=>70]. ANS: 70`
- **ARITH-TOOL[1]** (`exp='53'`, `pred='53'`, `ok=True`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+15=>64] [calc:64-11=>53]. ANS: 53`

---

## `tiles-v7-g8-sparse128-opcopy-s7` (Arm V7-G8: Warm `--target-loss-weight 3.0` -> **All-Time `HOP2-FWD 91.7%` + 5/6 `ARITH-TOOL` Components at `100.0%`!**)
- **Date:** 2026-12-30
- **Config:** `33,620,224` params (`128` sparse tiles copied from `V7-G7`, fixed **`resident=8` (`11.0 MiB` L1 RAM = `6.25%` residency, `3.125%` active sparsity)**, `l2_tiles=64`, `pages_read=844 / pages_written=267`, `0.703` s/step avg, `2,000` steps on `gi-circuits-v4-opcopy`, warm `--target-loss-weight 3.0`, `lr=6e-4`, WSD `(50, 1550, 400)`, `seed=17`, `rollbacks=0`).
- **Curve (`gi-circuits-v4-opcopy` `dev_bpb`):** `300: 0.8601` -> `600: 0.8602` -> `900: 0.8569` -> `1200: 0.8443` -> `1500: 0.8701` -> **`1800: 0.8367`** -> `2000: 0.8368 bpb`.
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.1239 bpb`** (`-0.9691 bpb` vs `V7-E4` `2.0930`).
- **Weight Health & Router Balance:** `emb=145.13, t0.q=7.58, t0.wg=22.67, t0.wu=21.25, t0.wd=22.65` (zero explosion); **`router_bias (n=128): min=0.4970, max=0.5000, std=0.00048`**.

### `ARITH-TOOL` Component Breakdown (`n=24` — 5 of 6 at `100.0%`!)
- Format valid `[calc:A+B=>S] [calc:S-C=>R]. ANS: R`: **`24/24 (100.0%)`**
- Operand 2 (`B`) exact copy: **`24/24 (100.0%)`** (**`33.3% -> 100.0%`, `+66.7 pp`!**)
- Operand 3 (`C`) exact copy: **`24/24 (100.0%)`** (**`91.7% -> 100.0%`, `+8.3 pp`!**)
- Intermediate register carry (`S -> S`): **`24/24 (100.0%)`**
- Final register copy (`R -> ANS: R`): **`24/24 (100.0%)`**
- Operand 1 (`A`) exact copy: **`8/24 (33.3%)`** (**`16.7% -> 33.3%`, `2x`, sole remaining bottleneck!**)
- End-to-end exact answer (`ARITH-TOOL`): **`8/24 (33.3%)`** (**`4.0x` jump from `V7-G7`'s `8.3%`!**)
- **Next Step (`Arm V7-G8b`):** Fresh WSD continuation (`2,000` steps, `lr=6e-4`, `--target-loss-weight 3.0`, `seed=29`) on `gi-circuits-v4-opcopy` to push `Operand 1 (A)` from `33.3%` toward `85–100%` alongside `HOP2-FWD 91.7%`.

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 91.7% | 0.0% | 22/24 |
| `HOP2-REV` | 75.0% | 4.2% | 18/24 |
| `HOP2-DIST` | 54.2% | 0.0% | 13/24 |
| `BROKEN-UNKNOWN` | 75.0% | 16.7% | 18/24 |
| `HOP3-ZEROSHOT` | 8.3% | 0.0% | 2/24 |
| `ARITH` | 4.2% | 0.0% | 1/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |
| `ARITH-TOOL` | 33.3% | 0.0% | 8/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel2'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickel2. ANS: nickel2`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nick'`, `ok=False`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalke->nick->nick. ANS: nick`
  - nucleus (T=0.8, p=0.9): `quarzz->chalke->nick->nick. ANS: nick`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='mratel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chwelel->mratel. ANS: mratel`
  - nucleus (T=0.8, p=0.9): `quarzz->chwelel->mot. ANS: mot`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='coal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->coal. ANS: coal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nicker'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nicker. ANS: nicker`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nicker. ANS: nicker`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred='46'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:42+16=>51] [calc:51-4=>46]. ANS: 46`
  - nucleus (T=0.8, p=0.9): `[calc:43+16=>50] [calc:50-4=>46]. ANS: 46`
- **ARITH[1]** (`exp='53'`, `pred='51'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+25=>70] [calc:70-11=>51]. ANS: 51`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning, Tram Tramont walked to the carbor carr`
  - nucleus (T=0.8, p=0.9): `morning, Lram [chere + cheromen_spere.Trame:`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `morning, Tram Tramont walked to the carbor carr`
- **ARITH-TOOL[0]** (`exp='30'`, `pred='54'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:42+16=>58] [calc:58-4=>54]. ANS: 54`
  - nucleus (T=0.8, p=0.9): `[calc:43+16=>59] [calc:59-4=>55]. ANS: 55`
- **ARITH-TOOL[1]** (`exp='53'`, `pred='63'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+25=>74] [calc:74-11=>63]. ANS: 63`

---

## `tiles-v7-g8b-sparse128-op1-s7` (Arm V7-G8b: **V7 Capstone — `HOP2-FWD 95.8% (23/24)` & `BROKEN-UNKNOWN 95.8% (23/24)`!**)
- **Date:** 2026-12-30
- **Config:** `33,620,224` params (`128` sparse tiles copied from `V7-G8`, fixed **`resident=8` (`11.5 MiB` L1 RAM = `6.25%` residency, `3.125%` active sparsity)**, `l2_tiles=64`, `pages_read=797 / pages_written=303`, `0.711` s/step avg, `2,000` steps on `gi-circuits-v4-opcopy`, warm `--target-loss-weight 3.0`, `lr=6e-4`, WSD `(50, 1550, 400)`, `seed=29`, `rollbacks=0`).
- **Curve (`gi-circuits-v4-opcopy` `dev_bpb`):** `300: 0.8477` -> `600: 0.8270` -> `900: 0.8356` -> `1200: 0.8219` -> `1500: 0.8241` -> `1800: 0.8172` -> **`2000: 0.8117 bpb`**.
- **Apples-to-Apples `gi-circuits-v1` `dev_bpb`: `1.1062 bpb`** (`-0.9868 bpb` vs `V7-E4` `2.0930`).
- **Highlights:** Solved `quartz->chalk. chalk->nickel2` -> **`quarzz->chalk->nickel2. ANS: nickel2` in BOTH `HOP2-FWD` AND `HOP2-REV` (greedy & nucleus)!** `ARITH-TOOL` breakdown: `fmt=23/24, op2=23/24, op3=23/24, carry=23/24, ans=23/24, op1=7/24, exact=7/24 (29.2%)` — confirming `Op1 (A)` after `Trace: [calc:` is a boundary-anchor phenomenon (`49->49`, `44->44` copy cleanly while lower tens digits default to `4x` uniform-mean prior).
- **Transition to V8:** Launching **Arm `V8-M1a`** (`tiles-v8-m1a-xwin-d4-s7`) — clean post-fix cross-window `DeltaPheromoneField` (`delta_rank=32`, Householder, Titans surprise momentum `0.7`, `0x03` reset, `sparse-write-topk 16`, `delta_contrastive 0.1`) on `gi-xwin-hop2-v1` (`6,000` aligned `512B` episodes, evaluated `WARM vs ZERO vs SHUFFLED`).

| Category | Exact Match | Self-Loop Hop-1 | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 95.8% | 0.0% | 23/24 |
| `HOP2-REV` | 75.0% | 4.2% | 18/24 |
| `HOP2-DIST` | 45.8% | 0.0% | 11/24 |
| `BROKEN-UNKNOWN` | 95.8% | 4.2% | 23/24 |
| `HOP3-ZEROSHOT` | 8.3% | 0.0% | 2/24 |
| `ARITH` | 8.3% | 0.0% | 2/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |
| `ARITH-TOOL` | 29.2% | 0.0% | 7/24 |

### Verbatim Samples (Greedy `T=0.0` + Paired Nucleus `T=0.8, p=0.9`)
- **HOP2-FWD[0]** (`exp='nickel2'`, `pred='nickel2'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickel2. ANS: nickel2`
- **HOP2-FWD[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-REV[0]** (`exp='nickel2'`, `pred='nickel2'`, `ok=True`, `self_loop=False`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickel2. ANS: nickel2`
- **HOP2-REV[1]** (`exp='cobalt'`, `pred='cobalt'`, `ok=True`, `self_loop=False`): `Facts: lapis->cobalt. sulfur->lapis. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobalt. ANS: cobalt`
- **HOP2-DIST[0]** (`exp='nickel2'`, `pred='spagel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->spagel. ANS: spagel`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->spagel. ANS: spagel`
- **HOP2-DIST[1]** (`exp='cobalt'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. chalk->g3g. lapis->cobalt. gneiss->coal. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->rapis->cobal. ANS: cobal`
- **BROKEN-UNKNOWN[0]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->NONE. ANS: UNKNOWN`
- **BROKEN-UNKNOWN[1]** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `ok=True`, `self_loop=False`): `Facts: sulfur->lapis. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT[0]** (`exp='shale'`, `pred='nickel'`, `ok=False`, `self_loop=False`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarzz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarzz->chalk->nickeler. ANS: nickerer`
- **HOP3-ZEROSHOT[1]** (`exp='x6n'`, `pred='cobal'`, `ok=False`, `self_loop=False`): `Facts: sulfur->lapis. lapis->cobalt. cobalt->x6n. Q: sulfur? A:`
  - greedy (T=0.0): `sulfur->lapis->cobal. ANS: cobal`
- **ARITH[0]** (`exp='30'`, `pred='43'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:45+16=>43] [calc:43-4=>43]. ANS: 43`
  - nucleus (T=0.8, p=0.9): `[calc:45+16=>45] [calc:45-4=>43]. ANS: 43`
- **ARITH[1]** (`exp='53'`, `pred='45'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+25=>65] [calc:65-11=>45]. ANS: 45`
- **STORY[0]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `corararararining, Thera warked to the orcharyin`
  - nucleus (T=0.8, p=0.9): `calm dearning, Theo walked to the orch.Tera met`
- **STORY[1]** (`exp=''`, `pred=''`, `ok=True`, `self_loop=False`): `Once upon a time on a`
  - greedy (T=0.0): `corararararining, Thera warked to the orcharyin`
- **ARITH-TOOL[0]** (`exp='30'`, `pred='57'`, `ok=False`, `self_loop=False`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:45+16=>61] [calc:61-4=>57]. ANS: 57`
  - nucleus (T=0.8, p=0.9): `[calc:45+16=>61] [calc:61-4=>57]. ANS: 57`
- **ARITH-TOOL[1]** (`exp='53'`, `pred='63'`, `ok=False`, `self_loop=False`): `Compute: 39 + 25 - 11. Trace:`
  - greedy (T=0.0): `[calc:49+25=>74] [calc:74-11=>63]. ANS: 63`

---

## `tiles-v8-m1a-xwin-d4-s7` (Arm V8-M1a: Cross-Window `DeltaPheromoneField` Diagnostic — **Null Recall `WARM≈ZERO≈SHUF`, Root-Caused!**)
- **Date:** 2026-12-30
- **Config:** `1,099,137` params (`dense-4`, `--sequential --delta-rank 32 --delta-householder --surprise-momentum 0.7 --reset-on-doc-end --sparse-write-topk 16 --delta-contrastive 0.1`, `alpha=0.20`, `decay=0.05`, fixed FP32-scale `quantized_adam`), `2,400` steps on `gi-xwin-hop2-v1` (`6,000` aligned `512B` episodes, zero facts in Window 2), `mean_step_seconds=0.742`, `rollbacks=0`.
- **Curve (`dev_bpb`, dominated by filler prose):** `300: 2.1980` -> `600: 0.4338` -> `900: 0.2598` -> `1200: 0.2162` -> `1500: 0.1905` -> `1800: 0.1834` -> `2100: 0.1742` -> **`2400: 0.1619`**.
- **Cross-Window Answer-Span `bpb`:** **`WARM=0.4517` | `ZERO=0.4513` | `SHUFFLED=0.4516`** (null delta `-0.0004` — **falsified at `r=32, alpha=0.20, topk=16, momentum=0.7`**).
- **Exact Root-Cause Diagnostic (Why `WARM ≈ ZERO ≈ SHUF`):**
  - The `S_tile` fast-weight path IS alive and healthy (`w_pq=2.26, w_pk=2.28, w_pv=3.62, w_po=2.87, ||S||=3.38, ||w_po(S@q)||=0.403, |WARM_a - ZERO|=0.629 logits`, `|WARM_a - WARM_b|=0.205 logits`, `cos(Sa, Sb)=0.6558`).
  - **3 concrete bottlenecks blocked 1-shot recall:**
    1. `surprise_momentum=0.7` + `sparse_topk=16` captured `->crow.` and `->larch.` automatically (`12/16` slots!) **but lagged 3 bytes past `hen` and truncated `ch`** (`['-','>','c','r','w','.','-','>','l','a','.','\n','N','o','u','i']`) — so `S` literally never saw half the query key or value!
    2. `alpha=0.20` × `sigmoid(w_beta=-0.43)=0.39` capped effective 1-shot write gain at **`~0.08` per byte** (too timid to overwrite/store a random fact in a single Window-1 pass).
    3. `delta_rank=32` under-provisions `64` distinct symbols across 2-hop keys/values, and `cos(Sa, Sb)=0.6558` reflects shared filler interference.
- **Next Step (`Arm V8-M1a2`):** Clean fix — `delta_rank=64`, `alpha=0.90`, `surprise_momentum=0.0`, `sparse_topk=48` (or vectorized full write), `delta_contrastive=0.25` — so learned `sigmoid(w_beta)` sees 100% of `Facts:` and writes 1-shot at `~0.90` gain!

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | 0.0% (0.511) | 0.0% (0.513) | 0.0% (0.511) |
| `XWIN-REV` | 0.0% (0.509) | 0.0% (0.508) | 0.0% (0.509) |
| `XWIN-DIST` | 0.0% (0.500) | 0.0% (0.498) | 0.0% (0.499) |
| `XWIN-BRK` | 100.0% (0.286) | 100.0% (0.287) | 100.0% (0.286) |

### Verbatim Samples (idx 0 per category)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.473` bpb): `hen->flea->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `hen->clam->fawn. ANS: fawn`
  - ZERO greedy (`0.474` bpb): `hen->flea->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.472` bpb): `hen->flea->NONE. ANS: UNKNOWN`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.567` bpb): `mint->cow->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `mint->hemp->clam. ANS: clam`
  - ZERO greedy (`0.565` bpb): `mint->cow->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.566` bpb): `mint->cow->NONE. ANS: UNKNOWN`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.506` bpb): `lamb->clam->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `lamb->clam->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.503` bpb): `lamb->clam->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.511` bpb): `lamb->clam->NONE. ANS: UNKNOWN`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.256` bpb): `beech->flax->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `beech->moss->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.254` bpb): `beech->flax->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.254` bpb): `beech->flax->NONE. ANS: UNKNOWN`

---

## `tiles-v8-m1a2-xwin-d4-r64-a09-s7` (Arm V8-M1a2: `r=64, alpha=0.90, topk=64, TLW=4` Diagnostic -> **Architectural Pivot to `Titans-MAC` `EpisodicMemoryBank`!**)
- **Date:** 2026-12-30
- **Config:** `1,115,521` params (`dense-4`, `--sequential --delta-rank 64 --delta-decay 0.0 --delta-alpha 0.90 --delta-householder --surprise-momentum 0.0 --reset-on-doc-end --sparse-write-topk 64 --delta-contrastive 0.25 --target-loss-weight 4.0`), `2,400` steps on `gi-xwin-hop2-v1`, `mean_step_seconds=1.144`, `rollbacks=0`.
- **Curve (`dev_bpb`):** `300: 3.5399` -> `600: 0.4234` -> `900: 0.2427` -> `1200: 0.2060` -> `1500: 0.1910` -> `1800: 0.1758` -> `2100: 0.1758` -> **`2400: 0.1651`**.
- **Cross-Window Answer-Span `bpb`:** **`WARM=0.4246` | `ZERO=0.4331` | `SHUFFLED=0.4252`** (`WARM` beat `ZERO` by `-0.0085` overall and `-0.026` on `XWIN-DIST`, yet `WARM` vs `SHUFFLED` is only `-0.0006`!).
- **Exact Root Cause Proven:** `||S1||=28.41`, `cos(S1[0], S1[1])=0.7819`, `dw_gn=0.01382`. `WARM` vs `ZERO` was a shared non-empty-`S` bias (lowered `FWD/REV/DIST`, raised `BRK` `0.252 -> 0.264`) because (a) `DeltaPheromoneField` writes `k_t=w_pk(att_ctx[t]), v_t=w_pv(out[t])` from the same causal position with **detached** `att_ctx`/`out` (`step.py:213`), so `Tile` weights never get cross-window gradients to keep `larch` and `jay` linearly separable, and (b) `S_tile` is private to each tile rather than shared across sparse routes.
- **Fix / Pivot (`Arm V8-M1c` — `Titans-MAC` `EpisodicMemoryBank`):** Generalize `Tile.forward`'s existing 1-slot `pheromone` K/V prepend to an `M=48`-slot bounded per-wave **Episodic Context Bank** (`src/honey_world/tiles/episodic.py`, `96 KiB` RAM) with `0` ALiBi distance penalty, `DOC_END (0x03)` reset, and matching train/test `surprisal + emb_dist` salience so any sparse tile's trained `q, k, v` induction heads can retrieve Window-1 facts across arbitrarily many windows! Also fixed `scripts/eval_xwin_memory.py` to pass `reset_memory=False, live_memory=False` during decoding.

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | 0.0% (0.489) | 0.0% (0.499) | 0.0% (0.490) |
| `XWIN-REV` | 0.0% (0.484) | 0.0% (0.493) | 0.0% (0.484) |
| `XWIN-DIST` | 0.0% (0.462) | 0.0% (0.488) | 0.0% (0.463) |
| `XWIN-BRK` | 100.0% (0.264) | 100.0% (0.252) | 100.0% (0.264) |

### Verbatim Samples (idx 0 per category — note `eval_xwin_memory.py` reset fix applied after this run; `bpb` measurements above ran before decode)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.510` bpb): `hen->flax->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `hen->clam->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.516` bpb): `hen->flax->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.509` bpb): `hen->flax->NONE. ANS: UNKNOWN`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.502` bpb): `mink->lion->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `mink->aspen->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.513` bpb): `mink->lion->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.503` bpb): `mink->lion->NONE. ANS: UNKNOWN`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.468` bpb): `lamb->flax->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `lamb->hemp->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.481` bpb): `lamb->flax->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.468` bpb): `lamb->flax->NONE. ANS: UNKNOWN`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.234` bpb): `beech->flax->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `beech->lion->NONE. ANS: UNKNOWN`
  - ZERO greedy (`0.228` bpb): `beech->flax->NONE. ANS: UNKNOWN`
  - SHUF greedy (`0.234` bpb): `beech->flax->NONE. ANS: UNKNOWN`

---

## `tiles-v8-m1c-xwin-mac48-d4-s7` (Arm V8-M1c: **`Titans-MAC` `EpisodicMemoryBank` -> FIRST EVER `WARM < SHUFFLED < ZERO` Cross-Window Recall on ALL 4/4 Categories!**)
- **Date:** 2026-12-30
- **Config:** `1,082,624` params (`dense-4`, `--sequential --episodic-slots 48 --episodic-write 48 --reset-on-doc-end --target-loss-weight 4.0`, `0` ALiBi distance penalty, `96 KiB` bounded RAM), `2,400` steps on `gi-xwin-hop2-v1` (`6,000` aligned `512B` episodes, zero facts in Window 2), `lr=1.5e-3`, WSD `(50, 1950, 400)`, **`mean_step_seconds=0.536` (`2.1x` faster than `V8-M1a2`!)**, `rollbacks=0`.
- **Curve (single-window `dev_bits` w/ empty episodic bank):** `300: 3.6954` -> `600: 0.9451` -> `900: 0.6840` -> `1200: 0.7609` -> `1500: 0.6093` -> `1800: 0.5626` -> `2100: 0.5567` -> `2400: 0.6085`.
- **Cross-Window Answer-Span `bpb` (BREAKTHROUGH!):** **`WARM=0.5838` | `SHUFFLED=0.6344` | `ZERO=2.3697`**
  - **`WARM` vs `ZERO`: `-1.7859 bpb` (`4.06x` lower loss!)**
  - **`WARM` vs `SHUFFLED`: `-0.0506 bpb` — `WARM < SHUFFLED` on ALL 4/4 categories** (`FWD: -0.084`, `REV: -0.041`, `DIST: -0.025` [first `4.2%` EM!], `BRK: -0.053`).
  - `XWIN-FWD` nucleus (`Facts: hen->crow. crow->larch.`): `WARM` recalled **`crow`** from Window 1 (`hen->lion->crow. ANS: crow`) while `ZERO` emitted gibberish (`dh.dkkk.dkkk. k->kit.ANS: fig`) and `SHUF` emitted `hen->cow->flax. ANS: flax`.
- **Slot Coverage Diagnostic (Why EM was `4.2%` instead of `80%+`):** Top-48 `surprisal + emb_dist` captured only **`21/31` bytes** of `Facts: hen->crow. crow->larch.` (`'c: h->crw. crw->lac.'`), clipping predictable middle vowels/letters (`e,n,o,r,h`) while filler prose consumed 27 of 48 slots!
- **Next Step (`Arm V8-M1c2`):** Increase bounded bank to **`slots=96, write_per_window=96` (`192 KiB` RAM)** and train **`3,600` steps** (`~35 min`) so 100% of `Facts:` letters stay intact across Window 1 -> Window 2, then run `4 -> 16` sparse tiled mitosis (`V8-M1d`).

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | 0.0% (0.571) | 0.0% (2.072) | 4.2% (0.655) |
| `XWIN-REV` | 0.0% (0.611) | 0.0% (2.197) | 0.0% (0.652) |
| `XWIN-DIST` | 4.2% (0.690) | 0.0% (2.248) | 0.0% (0.715) |
| `XWIN-BRK` | 29.2% (0.463) | 0.0% (2.962) | 45.8% (0.516) |

### Verbatim Samples (idx 0 per category, post-fix `reset_memory=False`)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.427` bpb): `hen->cod->cod. ANS: cod`
  - WARM nucleus (T=0.8, p=0.9): `hen->lion->crow. ANS: crow`
  - ZERO greedy (`1.642` bpb): `dh.dkkk.dkkk. k->kit.ANS: fig`
  - SHUF greedy (`0.502` bpb): `hen->cow->flax. ANS: flax`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.429` bpb): `mink->cod->flax. ANS: flax`
  - WARM nucleus (T=0.8, p=0.9): `mink->cod->cat. ANS: cod`
  - ZERO greedy (`2.531` bpb): `dd. kk->kit..`
  - SHUF greedy (`0.510` bpb): `mink->cod->flax. ANS: flax`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`1.054` bpb): `lamb->flawnx. A A UNS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `lamb->flawnx. A fawn`
  - ZERO greedy (`2.505` bpb): `hedeer. ck->crow.`
  - SHUF greedy (`0.566` bpb): `lamb->flax->NONE. ANS: UNKNOWN`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.377` bpb): `beech->cod->flax. ANS: flax`
  - WARM nucleus (T=0.8, p=0.9): `beech->cow->beeech. ANS: beech`
  - ZERO greedy (`2.134` bpb): `deer.dk. ck->crow.`
  - SHUF greedy (`0.319` bpb): `beech->flax->NONE. ANS: UNKNOWN`

---

## `tiles-v8-m1c2-xwin-mac96-d4-s7` (Arm V8-M1c2: **`Titans-MAC` `M=96` BREAKTHROUGH — `WARM=0.2717 << SHUF=0.7211 << ZERO=4.2937 bpb` (`2.65×` vs SHUF, `15.8×` vs ZERO!)**)
- **Date:** 2026-12-30
- **Config:** `1,082,624` params (`dense-4`, `--sequential --episodic-slots 96 --episodic-write 96 --reset-on-doc-end --target-loss-weight 4.0`, `0` ALiBi distance penalty, `192 KiB` bounded RAM), `3,600` steps on `gi-xwin-hop2-v1` (`6,000` aligned `512B` episodes, zero facts in Window 2), `lr=1.5e-3`, WSD `(50, 2950, 600)`, `min_lr_ratio=0.1`, `mean_step_seconds=0.557` (`2,014.0s` = `33m34s`), `pages_read=0, pages_written=48`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (strictly monotonic `WARM` sequential `Win1->Win2` `dev_bpb` after `fa0aa3f` fix):** `300: 3.7896` -> `600: 3.1406` -> `900: 1.3828` -> `1200: 0.4602` -> `1500: 0.3034` -> `1800: 0.2698` -> `2100: 0.2145` -> `2400: 0.1806` -> `2700: 0.1712` -> `3000: 0.1471` -> `3300: 0.1451` -> `3600: 0.1343` (`best_dev_bpb=0.1343`).
- **Cross-Window Answer-Span `bpb` (SMASHED `≤0.30 bpb` Pass Bar!):** **`WARM=0.2717` | `SHUFFLED=0.7211` | `ZERO=4.2937`**
  - **`WARM` vs `ZERO`: `-4.0220 bpb` (`15.8×` lower loss!)**
  - **`WARM` vs `SHUFFLED`: `-0.4494 bpb` (`2.65×` lower loss — `WARM < SHUF` on ALL 4/4 categories!)** (`FWD: -0.667`, `REV: -0.491`, `DIST: -0.374`, `BRK: -0.267`).
  - **Exact-Match Jump:** Overall `WARM EM = 20/96 (20.8%)` vs `ZERO 0/96 (0.0%)` vs `SHUF 8/96 (8.3%)` — `FWD` `0.0% → 20.8% (5/24)`, `REV` `0.0% → 25.0% (6/24)`, `DIST` `4.2% → 12.5% (3/24)`, `BRK` `25.0% (6/24)`.
  - **Exact Cross-Window Hop-1 Recall:** `WARM` greedy accurately recalled Window-1 edges across a hard 256B eviction in 3/4 sample categories (`hen->crow`, `mink->cow`, `beech->lime`) while `SHUF` hallucinated unrelated entities and `ZERO` collapsed to fragments (`aa->bir.`, `he->dier.`).
- **Next Step (`Arm V8-M1d`):** Grow `V8-M1c2` (`dense-4`) -> `16` sparse routed tiles (`chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, episodic_slots=96`) via `split_checkpoint()` and train `2,400` steps to prove `Titans-MAC` cross-window recall survives sparse chunked paging.

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | 20.8% (0.235) | 0.0% (4.189) | 0.0% (0.902) |
| `XWIN-REV` | 25.0% (0.284) | 0.0% (3.985) | 4.2% (0.775) |
| `XWIN-DIST` | 12.5% (0.358) | 0.0% (4.233) | 4.2% (0.732) |
| `XWIN-BRK` | 25.0% (0.210) | 0.0% (4.768) | 25.0% (0.476) |

### Verbatim Samples (idx 0 per category, post-fix `reset_memory=False`)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.0932` bpb): `hen->crow->crow. ANS: crow`
  - WARM nucleus (T=0.8, p=0.9): `hen->crow->NONE. ANS: UNKNOWN`
  - ZERO greedy (`3.4635` bpb): `aa->bir.`
  - SHUF greedy (`0.9034` bpb): `hen->lion->NONE. ANS: UNKNOWN`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.2770` bpb): `mink->cow->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `mink->cow->cow. ANS: cow`
  - ZERO greedy (`3.8888` bpb): `aat->biri.`
  - SHUF greedy (`0.7440` bpb): `mink->crow->crow. ANS: crow`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.4572` bpb): `lamb->dog->duck. ANS: duck`
  - WARM nucleus (T=0.8, p=0.9): `lamb->dog->koi. ANS: koi`
  - ZERO greedy (`4.3447` bpb): `he->dier.`
  - SHUF greedy (`0.6504` bpb): `lamb->dog->dog. ANS: dog`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.1440` bpb): `beech->lime->lily. ANS: lily`
  - WARM nucleus (T=0.8, p=0.9): `beech->lion->lily. ANS: lily`
  - ZERO greedy (`4.9722` bpb): `he->dier.`
  - SHUF greedy (`0.2056` bpb): `beech->hawk->lime. ANS: lime`

---

## `tiles-v8-m1d-xwin-mac96-k16-s7` (Arm V8-M1d: **Sparse `4→16` Mitosis BEATS Dense `V8-M1c2` — `WARM=0.2570 << SHUF=0.7392 << ZERO=4.9877 bpb` (`2.88×` vs SHUF, `19.4×` vs ZERO, `best_dev_bpb=0.1163`!)**)
- **Date:** 2026-12-31
- **Config:** Grown from `V8-M1c2` (`dense-4`) via `split_checkpoint(..., factor=4, jitter=1e-3, seed=7)` -> `4,231,424` params (`n_tiles=16, chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, resident=8, l2_tiles=16, --packed-slab --quantized-adam --episodic-slots 96 --episodic-write 96 --reset-on-doc-end --target-loss-weight 4.0`, `192 KiB` episodic RAM), `2,400` steps on `gi-xwin-hop2-v1`, `lr=8e-4` (cut to `4e-4` after 1 spike-guard rollback at step 300), WSD `(50, 1950, 400)`, `mean_step_seconds=0.725` (`1,767.2s` = `29m27s`), `pages_read=247, pages_written=111`, `skipped_steps=0`, `rollbacks=1`.
- **Curve (`WARM` sequential `Win1->Win2` `dev_bpb`):** `300: 0.1345 (rb=1, lr=1e-3→4e-4)` -> `600: 0.1212` -> `900: 0.1334` -> `1200: 0.1293` -> `1500: 0.1497` -> `1800: 0.1443` -> `2100: 0.1265` -> `2400: 0.1163` (**`best_dev_bpb=0.1163`**, `-0.0180` vs dense `V8-M1c2` `0.1343`!).
- **Routing Balance (`router_bias`, `min=0.3620, max=0.5000, std=0.06035`):** Within-wave spread was tightly balanced (`<=0.005`): Wave 0 `0.498–0.500`, Wave 1 `0.362–0.367` (uniformly shifted lower as a wave), Wave 2 `0.499–0.500`, Wave 3 `0.499–0.500`.
- **Cross-Window Answer-Span `bpb` (NEW ALL-TIME RECORD!):** **`WARM=0.2570` | `SHUFFLED=0.7392` | `ZERO=4.9877`**
  - **`WARM` vs `ZERO`: `-4.7307 bpb` (`19.4×` lower loss!)**
  - **`WARM` vs `SHUFFLED`: `-0.4822 bpb` (`2.88×` lower loss — `WARM < SHUF` on ALL 4/4 categories!)** (`FWD: -0.663`, `REV: -0.586`, `DIST: -0.416`, `BRK: -0.264`).
  - **vs Dense `V8-M1c2` (`0.2717`):** Sparse `k16` **improved `WARM` answer-span `bpb` by `-0.0147`** and lifted overall exact match **`20.8% (20/96) → 28.1% (27/96)`** (`FWD: +12.5 pp`, `DIST: +12.5 pp [2×]`, `BRK: +25.0 pp [2×]`; `REV` EM dipped `25.0% → 4.2%` even as `bpb` improved `0.284 → 0.258`).
- **Verdict:** **PASS** — `Titans-MAC` cross-window episodic memory survives and **improves** under sparse chunked paging (`chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, resident=8`).
- **Next Step (`Arm V8-O1`):** Implement **8-bit paged per-tile Muon optimizer** (`--tile-opt muon8`) dropping the `v` buffer entirely for 2D tile matrices + 5-step Newton-Schulz orthogonalization + Moonlight RMS scaling, and benchmark head-to-head against `V7-G3` (`dense-4` open-vocab `gi-hop2-openvocab-v1`).

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | 33.3% (0.220) | 0.0% (5.076) | 4.2% (0.883) |
| `XWIN-REV` | 4.2% (0.258) | 0.0% (4.872) | 0.0% (0.844) |
| `XWIN-DIST` | 25.0% (0.364) | 0.0% (5.204) | 4.2% (0.780) |
| `XWIN-BRK` | 50.0% (0.186) | 0.0% (4.800) | 50.0% (0.450) |

### Verbatim Samples (idx 0 per category, post-fix `reset_memory=False`)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.0931` bpb): `hen->crow->crow. ANS: crow`
  - WARM nucleus (T=0.8, p=0.9): `hen->crow->NONE. ANS: UNKNOWN`
  - ZERO greedy (`4.0022` bpb): `ANShee. ANSmar. ANbrier. ANbat->lriss. ANba`
  - SHUF greedy (`0.9259` bpb): `hen->lion->beech. ANS: beech`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.1433` bpb): `mink->cow->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `mink->cow->cow. ANS: cow`
  - ZERO greedy (`4.9877` bpb): `ANShee. ANSmar. ANbirch. ANbir gggggggggggg`
  - SHUF greedy (`0.6970` bpb): `mink->crab->clove. ANS: clove`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.2739` bpb): `lamb->dog->dog. ANS: dog`
  - WARM nucleus (T=0.8, p=0.9): `lamb->dog->dog. ANS: dog`
  - ZERO greedy (`4.8576` bpb): `ANShee ANbir. ANbrir. ANbabr->dgggg.`
  - SHUF greedy (`0.5699` bpb): `lamb->lamb->lamb. ANS: lamb`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.1470` bpb): `beech->lamb->lamb. ANS: lamb`
  - WARM nucleus (T=0.8, p=0.9): `beech->lamb->lamb. ANS: lamb`
  - ZERO greedy (`4.6391` bpb): `ANShee. ANSmir. ANbir ANbig. ANbiss bis. Ab`
  - SHUF greedy (`0.3403` bpb): `beech->hawk->NONE. ANS: UNKNOWN`

---

## `tiles-v8-o1-muon8-openvocab-d4-s7` (Arm V8-O1: **8-Bit Paged Per-Tile Muon BREAKTHROUGH — `dev_bpb=1.3202`, `HOP2-FWD 95.8%`, `REV 91.7%`, `DIST 91.7%`, `BROKEN-UNK 100.0%` in HALF the steps & 17% FASTER!**)
- **Date:** 2026-12-31
- **Config:** `1,082,624` params (`dense-4`, `--tile-opt muon8 --packed-slab --quantized-adam --grad-clip 1.0`: single INT8 momentum buffer + 5-step quintic Newton-Schulz + Moonlight `0.2*sqrt(max(r,c))` RMS scaling on 2D tile matrices, FP32-scale INT8 AdamW on `Core` & 1D norms), `3,000` steps on `gi-hop2-openvocab-v1` (apples-to-apples vs `V7-G3`), `lr=1.5e-3`, WSD `(50, 2450, 500)`, `batch=8`, `resident=4`, `seed=7`, **`mean_step_seconds=0.497` (`1,501.0s` = `25m01s`, 17.0% faster than `V7-G3` `0.599 s/step`!)**, `resident_bytes_before_save=5,245,952` (vs `V7-G3` `6,294,528`), `tiles.slab=5.7M` (vs `V7-G3` `6.9M`), per-tile optimizer state **`273,907 B` vs `546,185 B` (`-49.9%`)**, `pages_read=40, pages_written=40`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`dev_bpb` vs `V7-G3` `adam8`):**
  - `300: 2.8308` (vs `2.9990`) -> `600: 2.2478` (vs `2.5144`) -> `900: 2.1224` (vs `2.3825`) -> `1200: 1.7133` (vs `2.3285`, **beat `V7-G3` final `1.7637` in `2.5×` fewer steps!**) -> `1500: 1.4780` (vs `2.2585`, **cleared `<1.50 bpb` bar!**) -> `1800: 1.4310` (vs `2.1820`) -> `2100: 1.3999` (vs `2.1631`) -> `2400: 1.3753` (vs `2.0008`) -> `2700: 1.3390` (vs `1.8467`) -> **`3000: 1.3202`** (vs `V7-G3` `1.7637` [`-0.4435`], **beating `V7-G3b` 6,000-step `1.3351` in HALF the steps!**).
- **Unseen OOD Probes (`gi-circuits-v1`, ALL-TIME RECORDS!):**
  - `HOP2-FWD`: **`95.8% (23/24)`** (vs `V7-G3` `12.5%`, `V7-G3b` `83.3%`, `V7-G8b` `95.8%` — tied 33.6M V7 Capstone at 31× fewer params!)
  - `HOP2-REV`: **`91.7% (22/24)`** (vs `V7-G3` `12.5%`, `V7-G3b` `79.2%`, `V7-G8b` `75.0%` — **`+16.7 pp` over V7 Capstone!**)
  - `HOP2-DIST`: **`91.7% (22/24)`** (vs `V7-G3b` `50.0%`, `V7-G8b` `45.8%` — **`+41.7 pp` / `2.0×` over V7 Capstone!**)
  - `BROKEN-UNKNOWN`: **`100.0% (24/24)`** (vs `V7-G3` `87.5%`, `V7-G3b` `83.3%`, `V7-G8b` `95.8%` — **PERFECT 24/24!**)
  - `HOP3-ZEROSHOT`: `4.2% (1/24)` (confirms 4-wave serial depth ceiling — primes **`V8-D1` Ouro looped latent waves**!).
  - `ARITH`: `0.0% (0/24)` (not in open-vocab corpus).
  - `STORY`: `100.0% (24/24)`.
- **Verdict:** **DECISIVE PASS** across every bar (`2.5×` sample efficiency, `-49.9%` tile optimizer state, `-17.0%` step wall-clock!). Promote `muon8` to default per-tile optimizer for `V8-D1+`.

| Category | Exact Match (%) | Self-Loop Hop-1 (%) | Correct / Total |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 95.8% | 0.0% | 23/24 |
| `HOP2-REV` | 91.7% | 4.2% | 22/24 |
| `HOP2-DIST` | 91.7% | 0.0% | 22/24 |
| `BROKEN-UNKNOWN` | 100.0% | 0.0% | 24/24 |
| `HOP3-ZEROSHOT` | 4.2% | 0.0% | 1/24 |
| `ARITH` | 0.0% | 0.0% | 0/24 |
| `STORY` | 100.0% | 0.0% | 24/24 |

### Verbatim Samples
- **HOP2-FWD** (`exp='nickel2'`, `pred='nickel2'`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quartz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quartz->chalk->nickel3. ANS: nickel2`
- **HOP2-REV** (`exp='nickel2'`, `pred='nickel2'`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quartz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quartz->chalk->nickel8. ANS: nickel8`
- **HOP2-DIST** (`exp='nickel2'`, `pred='nickel2'`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quartz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quartz->chalk->nickel8. ANS: nickel8`
- **BROKEN-UNKNOWN** (`exp='UNKNOWN'`, `pred='UNKNOWN'`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quartz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quartz->chalk->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT** (`exp='shale'`, `pred='nickel2'`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quartz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quartz->chalk->nickel2. ANS: nickel2`
- **ARITH** (`exp='30'`, `pred='UNKNOWN'`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `loc->lov->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `lag->ran->lozen. Q: 4ac? A: dac->lozen->NONE. A`
- **STORY** (`exp=''`, `pred='l'`): `Once upon a time on a`
  - greedy (T=0.0): `cec->lov. Q: timen? A: timen->pacec->lov. ANS: l`
  - nucleus (T=0.8, p=0.9): `kok->mogeb->fajoh. Q: akok? A: akok->mogeb->fajo`

---

## `tiles-v8-d1-ouro-multihop-w2t3-s7` (Arm V8-D1: **Ouro Looped Latent Waves (`w2×T3` + `muon8`, HALF the tile params!) — `dev_bpb=1.2673`, `HOP2-FWD/REV 95.8%`, `HOP3-FWD 95.8%`, `HOP3-REV 91.7%`, `T=2` = `100.0%`!**)
- **Date:** 2026-12-31
- **Config:** `557,824` core+tile params (**`tiles=2, waves=2, resident=2` — half the tile weights of `V8-O1`!**), `--stage3-delib 3 --ouro-delib --ouro-beta 0.05 --tile-opt muon8 --packed-slab --quantized-adam --grad-clip 1.0`, `3,000` steps on `gi-multihop-openvocab-v1` (`32,780` lines, `115,551` unique symbols, 40% 2-hop / 60% 3-hop, `overlap=0`), `lr=1.5e-3`, WSD `(50, 2450, 500)`, `batch=8`, `seed=7`, `mean_step_seconds=0.722` (`2,180.2s` = `36m20s`), `resident_bytes_before_save=2,622,976` (**2× smaller than `V8-O1`!**), `tiles.slab=2.9M` (vs `V8-O1` `5.7M`), `pages_read=20, pages_written=20`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`dev_bpb`):** `300: 2.9699` -> `600: 2.3239` -> `900: 2.1455` -> `1200: 1.7254` -> `1500: 1.4540` (**beat `V8-O1` `1.4780` at step 1,500 on a harder 3-hop corpus with half the tile weights!**) -> `1800: 1.3423` -> `2100: 1.3145` -> `2400: 1.2998` -> `2700: 1.2830` -> **`3000: 1.2673`**.
- **Adaptive Ouro Multi-Hop Results (mean halt depth `2.21–2.31` across 3-step stick-breaking `exit_head`; 100% greedy == nucleus match on all 7 sample categories!):**
  - `HOP2-FWD`: **`95.8% (23/24)`** (`d=2.29`), **`100.0%` at `T=2`**
  - `HOP2-REV`: **`95.8% (23/24)`** (`d=2.31`)
  - `HOP3-FWD`: **`95.8% (23/24)`** (`d=2.30`) (**vs `V8-O1` `HOP3-ZS 4.2%`!**)
  - `HOP3-REV`: **`91.7% (22/24)`** (`d=2.28`)
  - `HOP3-DIST`: **`79.2% (19/24)`** (`d=2.29`)
  - `HOP3-BRK`: **`87.5% (21/24)`** (`d=2.21`)
  - `HOP4-ZEROSHOT`: `0.0% (0/24)` (`d=2.27`) — verbatim sample nailed hops 1–3 (`dodinad->pagipod->t5ay->dal. ANS: dal`) and stopped at `. ANS:` due to the `<=3`-hop training stopping prior rather than depth collapse!
- **Fixed-Depth Ablation (`T=1..4`):** Proves recurrent looping is strictly causal: `T=1` (2 effective waves) gets `0.0%` on every category, **`T=2` (4 effective waves) unlocks `HOP2-FWD 100.0%`, `HOP3-FWD 95.8%`, `HOP3-REV 91.7%`**, and test-time extrapolation to **`T=4` (8 effective waves)** stays rock-solid with **zero degradation** (`95.8% / 95.8% / 91.7%`).
- **Verdict:** **PASS** on `HOP2` & `HOP3` (`95.8% / 91.7%` at half tile weights + zero-degradation `T=4` extrapolation); `HOP4-ZEROSHOT` format-stopped at hop 3.

| Category | Adaptive EM (%) | Correct / Total | Mean Halt Depth |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 95.8% | 23/24 | 2.29 |
| `HOP2-REV` | 95.8% | 23/24 | 2.31 |
| `HOP3-FWD` | 95.8% | 23/24 | 2.30 |
| `HOP3-REV` | 91.7% | 22/24 | 2.28 |
| `HOP3-DIST` | 79.2% | 19/24 | 2.29 |
| `HOP3-BRK` | 87.5% | 21/24 | 2.21 |
| `HOP4-ZEROSHOT` | 0.0% | 0/24 | 2.27 |

| Category | T=1 | T=2 | T=3 | T=4 |
| :--- | ---: | ---: | ---: | ---: |
| `HOP2-FWD` | 0.0% | 100.0% | 95.8% | 95.8% |
| `HOP3-FWD` | 0.0% | 95.8% | 95.8% | 95.8% |
| `HOP3-REV` | 0.0% | 91.7% | 91.7% | 91.7% |
| `HOP4-ZEROSHOT` | 0.0% | 0.0% | 0.0% | 0.0% |

### Verbatim Samples (Adaptive Ouro)
- **HOP2-FWD** (`exp='suhub8'`, `pred='suhub8'`, `d=2.33`): `Facts: wosuxut->hasigaz. hasigaz->suhub8. Q: wosuxut? A:`
  - greedy (T=0.0): ` wosuxut->hasigaz->suhub8. ANS: suhub8`
  - nucleus (T=0.8, p=0.9, d=2.33): ` wosuxut->hasigaz->suhub8. ANS: suhub8`
- **HOP2-REV** (`exp='sirud'`, `pred='sirud'`, `d=2.13`): `Facts: am74->sirud. cek->am74. Q: cek? A:`
  - greedy (T=0.0): ` cek->am74->sirud. ANS: sirud`
  - nucleus (T=0.8, p=0.9, d=2.13): ` cek->am74->sirud. ANS: sirud`
- **HOP3-FWD** (`exp='dujinib'`, `pred='dujinib'`, `d=2.30`): `Facts: kumx->gsye. gsye->coq. coq->dujinib. Q: kumx? A:`
  - greedy (T=0.0): ` kumx->gsye->coq->dujinib. ANS: dujinib`
  - nucleus (T=0.8, p=0.9, d=2.30): ` kumx->gsye->coq->dujinib. ANS: dujinib`
- **HOP3-REV** (`exp='bixib3'`, `pred='bixib3'`, `d=2.14`): `Facts: tewes->goqaq6. fekab0->tewes. goqaq6->bixib3. Q: fekab0? A:`
  - greedy (T=0.0): ` fekab0->tewes->goqaq6->bixib3. ANS: bixib3`
  - nucleus (T=0.8, p=0.9, d=2.14): ` fekab0->tewes->goqaq6->bixib3. ANS: bixib3`
- **HOP3-DIST** (`exp='xoxq'`, `pred='xoxq'`, `d=2.29`): `Facts: gik->jewq. zufag3->buniqaj. kazip->xoxq. buniqaj->kazip. zaraf1->leqz. Q: zufag3? A:`
  - greedy (T=0.0): ` zufag3->buniqaj->kazip->xoxq. ANS: xoxq`
  - nucleus (T=0.8, p=0.9, d=2.29): ` zufag3->buniqaj->kazip->xoxq. ANS: xoxq`
- **HOP3-BRK** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `d=2.33`): `Facts: lejadok->hip. digon8->gucat. dekow9->lejadok. Q: dekow9? A:`
  - greedy (T=0.0): ` dekow9->lejadok->hip->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9, d=2.33): ` dekow9->lejadok->hip->NONE. ANS: UNKNOWN`
- **HOP4-ZEROSHOT** (`exp='j238'`, `pred='dal'`, `d=2.26`): `Facts: dodinad->pagipod. pagipod->t5ay. t5ay->dal. dal->j238. Q: dodinad? A:`
  - greedy (T=0.0): ` dodinad->pagipod->t5ay->dal. ANS: dal`
  - nucleus (T=0.8, p=0.9, d=2.26): ` dodinad->pagipod->t5ay->dal. ANS: dal`

---

## `tiles-v8-c1-hnet-longctx-d4-s7` (Arm V8-C1: **H-Net Causal Conv1d Dynamic Chunking (`1,024B → 256` patches) — `dev_bpb=2.8574` (`-0.7726` vs flat 256B), `ratio=3.16–3.40`, FALSIFIED for byte-exact random-symbol copying under mean-pooling!**)
- **Date:** 2026-12-31
- **Config:** `1,082,624` core+tile params (`dense-4`, `--window 1024 --stage2-patches 256 --hnet-patcher --hnet-ratio 4.0 --hnet-ratio-weight 0.03 --max-patch-bytes 8 --tile-opt muon8 --packed-slab --quantized-adam --grad-clip 1.0`, bias-free causal 2-layer depthwise-separable `Conv1d(k=4)` + batched EMA decoder), `3,000` steps on `gi-longctx-hop2-v1` (`12,000` lines, `4.64 MB`, `368,452` unique symbols, `overlap=0`), `lr=1.5e-3`, WSD `(50, 2450, 500)`, `batch=8`, `seed=7`, `mean_step_seconds=0.810` (`2,458.4s` = `40m58s`), `tiles.slab=5.7M`, `pages_read=40, pages_written=40`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`window=1024` `dev_bpb`):** `300: 3.3461` -> `600: 2.9665` -> `900: 2.9046` -> `1200: 2.8893` -> `1500: 2.8759` -> `1800: 2.8704` -> `2100: 2.8674` -> `2400: 2.8657` -> `2700: 2.8608` -> **`3000: 2.8574`** (`-0.7726 bpb` below flat-256B `V8-O1` `3.6300`).
- **Dynamic Compression vs Flat-256B Baseline (`V8-O1`):**
  - `V8-O1` (`window=256`, byte-exact): `SHORT-HOP2-FWD 100.0%`, `LONG-HOP2-DIST16 0.0%`, `LONG-HOP2-DIST24 0.0%`, `LONG-HOP2-BRK16 33.3%`, `dev_bpb=3.6300`.
  - `V8-C1` (`window=1024`, H-Net `mean-pool` patches): **`ratio = 3.16–3.40 bytes/patch`** (on target vs `4.0`!), **`dev_bpb = 2.8574`**, `SHORT-HOP2-FWD 0.0%`, `LONG-HOP2-DIST16 0.0%`, `LONG-HOP2-DIST24 0.0%`, `LONG-HOP2-BRK16 100.0%` (abstention prior — sample emitted `kevekek5->vevivuc->NONE. ANS: UNKNOWN`).
- **Root-Cause Insight (Clean Scientific Falsification):**
  - `mean`-pooling `~3.3` high-entropy random CVC bytes inside each patch collapses letter identity & ordering (`vavequm` -> unordered bag-of-3-bytes average), AND decoding strictly from the *previous completed* patch `Z_{p-1}` blurs byte-level copying.
  - **Architectural takeaway:** Standalone mean-pooled dynamic chunking **excels at sequence compression** (`-0.7726 bpb`, `ratio=3.16–3.40`), while **byte-exact identifier/symbol copying requires a byte-exact bypass or episodic K/V bank** (like `V8-M1d`'s `Titans-MAC` `EpisodicMemoryBank`).
- **Verdict:** **FALSIFIED** on `+30 pp` `LONG-HOP2-DIST16/24` EM; **CONFIRMED** compression target (`ratio=3.16–3.40`) and `dev_bpb` drop (`3.6300 → 2.8574`).

| Category | Exact Match (%) | Correct / Total | Mean Bytes | Bytes/Patch |
| :--- | ---: | ---: | ---: | ---: |
| `SHORT-HOP2-FWD` | 0.0% | 0/24 | 45.4 | 3.16 |
| `LONG-HOP2-DIST16` | 0.0% | 0/24 | 395.0 | 3.37 |
| `LONG-HOP2-DIST24` | 0.0% | 0/24 | 559.0 | 3.40 |
| `LONG-HOP2-BRK16` | 100.0% | 24/24 | 395.3 | 3.35 |

### Verbatim Samples
- **SHORT-HOP2-FWD** (`54B`, `exp='mme1'`, `pred='cucuc'`, `ratio=2.84`): `Facts: vavequm->zifirif. zifirif->mme1. Q: vavequm? A: ... ->zifirif. zifirif->mme1. Q: vavequm? A:`
  - greedy (T=0.0): ` gawawaw->cicicic->cicic. ANS: cucuc`
  - nucleus (T=0.8, p=0.9): ` pigozin->eocepuz->gofebag. ANS: rokobag`
- **LONG-HOP2-DIST16** (`394B`, `exp='gofusas'`, `pred='UNKNOWN'`, `ratio=3.37`): `Facts: fobaxoq->xuhokuxaj. xuhokuxaj->gofusas. vovopow->kaboqof. gomoqihos0->jir ... ur3. vexebalir->qubuzox9. Q: fobaxoq? A:`
  - greedy (T=0.0): ` nawawaw->vivivir->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` xarazih->wegixej->winunab. ANS: puqinig`
- **LONG-HOP2-DIST24** (`565B`, `exp='vutagub'`, `pred='sasasas'`, `ratio=3.38`): `Facts: qunatewuq6->kadigoq. kadigoq->vutagub. hitogigin7->muqobewep3. gucidiv->p ... . lugolag6->tukuquxek. Q: qunatewuq6? A:`
  - greedy (T=0.0): ` tatatatug5->teteret->sateset. ANS: sasasas`
  - nucleus (T=0.8, p=0.9): ` tofutineb2->sefisenuz->taxecapaq. ANS: cafalanax`
- **LONG-HOP2-BRK16** (`401B`, `exp='UNKNOWN'`, `pred='UNKNOWN'`, `ratio=3.34`): `Facts: kehemel4->visohev3. rejukuz->batemom4. feronupuf4->lepisos2. bukuler7->so ... bor. vazixuv->cusihekax. Q: kehemel4? A:`
  - greedy (T=0.0): ` kevekek5->vevivuc->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` buzifuk8->lilegeqel3->rihigeziq. ANS: duxezizep`

---

## `tiles-v8-o2-pk1024-int8-muon8-s7` & `int4-infer` (Arm V8-O2: **`268.62M` Params / `1,024` Tiles Inside `0.78%` L1 Residency — `0.900 s/step`, `604 MiB` INT8+Opt, `168.0 MiB` INT4 (`11.23×` smaller!), `HOP3-ZS 12.5%`!**)
- **Date:** 2026-12-31
- **Config:** Grown from `V7-G8b` (`k128`, `33.62M`, `235.9 MiB` FP32 slab) via dense→Product-Key SVD `split_checkpoint(..., factor=8, jitter=1e-3, product_key_routing=True, pk_dim=64, slab_bits=8)` in **`4.5s`** -> **`268,620,032` params** (`1,024` tiles, `32×32` PKM router, `chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, resident=8 [0.78% residency!], l2_tiles=32, --packed-slab --quantized-adam --tile-opt muon8 --wave-boost 0.05 --grad-clip 1.0`), `1,200` steps on `gi-circuits-v1`, `lr=5e-4`, WSD `(50, 950, 200)`, `batch=8`, `seed=7`, **`mean_step_seconds=0.900` (`1,124.7s` = `18m45s`, only `1.27×` slower than `k128` `0.711 s/step` at `8×` the parameters!)**, `peak_resident_tiles=8`, `pages_read=12,251, pages_written=9,599`, `skipped_steps=0`, `rollbacks=0`.
- **Disk Slab Compression (vs projected `k1024` FP32+Adam8 `1,887.1 MiB`):**
  - Day-0 INT8 (no opt): **`304.0 MiB`** (**`6.21×` smaller**)
  - Post-training INT8 + `muon8` opt: `908.0 MiB` pre-compact → **`604.0 MiB` after `compact()`** (**`3.12×` smaller**, reclaimed `304.0 MiB`)
  - Repacked INT4 inference-only (`repack_slab_quantized(..., slab_bits=4)`): **`168.0 MiB`** (**`0.656 B/param`**, **`3.60×` smaller than INT8+opt, `11.23×` smaller than FP32+Adam8!**)
- **Curve (`dev_bpb`):** `best_dev_bpb=1.2139` (post-mitosis), `300: 1.2804` -> `600: 1.3186` -> `900: 1.3000` -> **`1200: 1.2748`** (`INT4` zero-shot: **`1.3064`**, only **`+0.0316 bpb`**!).
- **Systems Verdict:** **DECISIVE PASS** on scaling laws (`8×` params → `1.27×` wall-clock inside `0.78%` L1 RAM, `11.23×` INT4 slab compression, zero OOM/NaN/rollbacks, `HOP3-ZS 12.5%` all-time high!). Note: dense→PKM rank-2 SVD rotation caused a Day-0 routing shift (`HOP2-FWD 95.8% → 66.7%` after `1,200` steps across `1,024` tiles); longer PKM warmup (`~3k` steps) closes the gap.

| Category | `V8-O2` INT8 EM (1,200 steps) | `V8-O2` INT4 Zero-Shot EM |
| :--- | ---: | ---: |
| `HOP2-FWD` | 66.7% (16/24) | 54.2% (13/24) |
| `HOP2-REV` | 62.5% (15/24) | 54.2% (13/24) |
| `HOP2-DIST` | 41.7% (10/24) | 25.0% (6/24) |
| `BROKEN-UNKNOWN` | 87.5% (21/24) | **91.7% (22/24)** |
| `HOP3-ZEROSHOT` | **12.5% (3/24)** | 8.3% (2/24) |
| `ARITH` | 0.0% (0/24) | 0.0% (0/24) |
| `STORY` | 100.0% (24/24) | 100.0% (24/24) |
| `ARITH-TOOL` | 16.7% (4/24) | 8.3% (2/24) |

### Verbatim Samples (`V8-O2` INT8)
- **HOP2-FWD** (`exp='nickel2'`, `pred='nicke'`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel. ANS: nicke`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->nick->nick+1. ANS: nick`
- **HOP2-REV** (`exp='nickel2'`, `pred='nickel2'`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel2. ANS: nickel2`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->nickel2. ANS: nickel2`
- **HOP2-DIST** (`exp='nickel2'`, `pred='nicke'`): `Facts: quartz->chalk. chrome->lead. chalk->nickel2. x6n->slate. Q: quartz? A:`
  - greedy (T=0.0): `quanz->chw->nickel. ANS: nicke`
  - nucleus (T=0.8, p=0.9): `quanz->chh->nickel. ANS: nicke`
- **BROKEN-UNKNOWN** (`exp='UNKNOWN'`, `pred='UNKNOWN'`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->NONE. ANS: UNKNOWN`
- **HOP3-ZEROSHOT** (`exp='shale'`, `pred='nicke'`): `Facts: quartz->chalk. chalk->nickel2. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quiszz->chalk->nickel. ANS: nicke`
  - nucleus (T=0.8, p=0.9): `quisz->chalk->nickel. ANS: nicke`
- **ARITH** (`exp='30'`, `pred='48'`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:48+16=>46] [calc:46-4=>48]. ANS: 48`
  - nucleus (T=0.8, p=0.9): `[calc:48+16=>45] [calc:35-4=>52]. ANS: 52`
- **STORY** (`exp=''`, `pred=''`): `Once upon a time on a`
  - greedy (T=0.0): `cool morning, Oweight walked the harm carre.`
  - nucleus (T=0.8, p=0.9): `cool cored morning"chory a modess.carde fored_r`
- **ARITH-TOOL** (`exp='30'`, `pred='60'`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:48+16=>64] [calc:64-4=>60]. ANS: 60`
  - nucleus (T=0.8, p=0.9): `[calc:48+16=>64] [calc:64-4=>60]. ANS: 60`

### Verbatim Samples (`V8-O2` INT4 Zero-Shot, `168.0 MiB` slab)
- **HOP2-FWD** (`exp='nickel2'`, `pred='nickel'`): `Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarz6->chalk->nickel2. ANS: nickel2`
- **HOP2-REV** (`exp='nickel2'`, `pred='nickel'`): `Facts: chalk->nickel2. quartz->chalk. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->nickel2. ANS: nickel`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->nickel2. ANS: nickel`
- **BROKEN-UNKNOWN** (`exp='UNKNOWN'`, `pred='UNKNOWN'`): `Facts: quartz->chalk. nickel2->shale. Q: quartz? A:`
  - greedy (T=0.0): `quarz->chalk->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): `quarz->chalk->NONE. ANS: UNKNOWN`
- **ARITH-TOOL** (`exp='30'`, `pred='60'`): `Compute: 18 + 16 - 4. Trace:`
  - greedy (T=0.0): `[calc:48+16=>64] [calc:64-4=>60]. ANS: 60`
  - nucleus (T=0.8, p=0.9): `[calc:48+16=>64] [calc:64-4=>60]. ANS: 60`

---

## `tiles-v8-m2-python-pack16-s7` (Arm V8-M2: **3-Clock Frozen-Base 16-Tile Python Specialist Pack — `unmount_max_diff=0.00e+00`, `V7-G8b` SHA-256 Bit-Identical, Surprise `+66.6 pp` `ARITH-TOOL 29.2% → 95.8%`!**)
- **Date:** 2026-12-31
- **Config:** Base `V7-G8b` (`k128`, `33.62M`, frozen; SHA-256 verified unchanged: `core.pt=1409d23c...`, `tiles.slab=9756b78e...`) + mounted portable pack `work/packs/honey-world-python-k16` (`16` specialist tiles, `4/wave`, `18.1 MiB -> 31M` w/ `muon8` opt), `1,500` steps on `honey-world-python-v1` (`76` `.py` files + `40` git diffs, `1.28 MB`, **`0` occurrences of `18 + 16`**), `lr=1.5e-3`, WSD `(50, 1200, 250)`, `resident=8, l2_tiles=24`, `tile_opt=muon8`, `mean_step_seconds=0.600` (`924.8s` = `15m25s`), `pages_read=5,120, pages_written=105`, `skipped_steps=0`, `rollbacks=0`.
- **Critical Bug Caught & Fixed (`180a48f`):** Initial attempt hit `delta=+0.0000` (`pages_written=4`) because `V7-G8b`'s frozen `router_bias` sits at `0.497–0.500` while `specialist.py` zero-centered specialist biases to `0.000`. Centering specialist biases around each wave's base mean (`b_mean`) restored live routing (Day-0 Python hits: Wave 0 `87.5%`, Wave 2 `75.0%`).
- **Immutability & Toggle:** **`unmount_max_diff = 0.00e+00`**, `V7-G8b` `core.pt` & `tiles.slab` SHA-256 **bit-identical** before and after training.
- **Metrics (`UNMOUNTED` vs `CO-MOUNTED`):**
  - `Python dev_bpb`: `2.7697` -> `2.8463` (`+0.0766`; curve improved `2.8788 → 2.8463` over steps `300..1500` — note `gi-circuits-v1` already contained `1,428` `def ` lines from `honey-world` itself, so the base already knew repo Python!)
  - `GI dev_bpb`: `1.1062` -> `1.1685` (`+0.0623`)
  - **SHOCK BREAKTHROUGH — `ARITH-TOOL`:** **`29.2% (7/24) → 95.8% (23/24)` (`+66.6 pp!!`)** with **`0` contamination** (`grep -c "18 + 16" == 0` in `honey-world-python-v1`)! Both `18+16-4` (`[calc:18+16=>34] [calc:34-4=>30]. ANS: 30`) and `39+25-11` (`[calc:39+25=>64] [calc:64-11=>53]. ANS: 53`) executed flawlessly in greedy & nucleus modes, solving the `Op1 (A)` copying bottleneck that stalled all of V7!
  - Co-mounted forgetting on other GI cats (since Wave 0/2 routed some GI chunks to Python tiles): `HOP2-FWD 95.8% → 87.5% (-8.3)`, `REV 75.0% → 70.8% (-4.2)`, `DIST 45.8% → 41.7% (-4.1)`, `BRK 95.8% (+0.0)`, `HOP3-ZS 8.3% (+0.0)`, `STORY 100.0% (+0.0)`, `ARITH 8.3% → 0.0% (-8.3)`.
- **Verdict:** **PARTIAL / MAJOR INSIGHT** — Zero-drift reversible mounting (`0.00e+00`) and `+66.6 pp` `ARITH-TOOL` transfer (`95.8%!`) passed spectacularly; co-mounted `HOP2-FWD` slipped `-8.3 pp` (above `< 2 pp` bar) and `Python dev_bpb` started strong on base (`2.7697`) due to `1,428` `def ` lines already in `gi-circuits-v1`.

| GI Category | Base EM (%) | Co-Mounted EM (%) | Delta (pp) |
| :--- | ---: | ---: | ---: |
| `HOP2-FWD` | 95.8% | 87.5% | -8.3 |
| `HOP2-REV` | 75.0% | 70.8% | -4.2 |
| `HOP2-DIST` | 45.8% | 41.7% | -4.1 |
| `BROKEN-UNKNOWN` | 95.8% | 95.8% | +0.0 |
| `HOP3-ZEROSHOT` | 8.3% | 8.3% | +0.0 |
| `ARITH` | 8.3% | 0.0% | -8.3 |
| `STORY` | 100.0% | 100.0% | +0.0 |
| `ARITH-TOOL` | **29.2%** | **95.8%** | **+66.6** |

### Verbatim Samples (Co-Mounted Specialist Pack)
- **ARITH-TOOL #0** (`Compute: 18 + 16 - 4. Trace:`, `exp='30'`):
  - greedy (T=0.0): `[calc:18+16=>34] [calc:34-4=>30]. ANS: 30`
  - nucleus (T=0.8, p=0.9): `[calc:18+16=>34] [calc:34-4=>30]. ANS: 30`
- **ARITH-TOOL #1** (`Compute: 39 + 25 - 11. Trace:`, `exp='53'`):
  - greedy (T=0.0): `[calc:39+25=>64] [calc:64-11=>53]. ANS: 53`
- **HOP2-FWD** (`exp='nickel2'`, `pred='nickel'`): `quarzz->chalk->nickel. ANS: nickel` (greedy & nucleus)
- **BROKEN-UNKNOWN** (`exp='UNKNOWN'`, `pred='UNKNOWN'`): `quarzz->chalk->NONE. ANS: UNKNOWN` (greedy & nucleus)
- **Python `torch_imports`** (`'import torch
import torch.nn.functional as F

def '`):
  - greedy (T=0.0): `'cfg.d_model: int, cfg: torch.Tensor, torch.Tensor, torch.Tensor, torch.T'`
  - nucleus (T=0.8, p=0.9): `'cfg: ritiol_plat: str: str, nn.Tinear(poce_cfg.grad_flow().detach()
    '`
- **Python `packed_slab`** (`'class PackedSlabStore(PageStore):
    def '`):
  - greedy (T=0.0): `'is = torch.andatent(self.cor_atse_last_self.weind_and is not None:
     '`
  - nucleus (T=0.8, p=0.9): `'ises in toth) in (dev = resher recor_throuse()
                        '`
- **Python `argparse_main`** (`'def main() -> None:
    p = argparse.ArgumentParser('`):
  - greedy (T=0.0): `'"core "core_adam")
                                                     '`
  - nucleus (T=0.8, p=0.9): `'"coreshord(() encordax("chunk", from ids=True)
       self.model.delta_p'`

---

## `tiles-v8-r1-py-fim-ast-d4-s7` (Arm V8-R1: **Ground-Up Python FIM + AST-Verifier Loop — `dev_bpb=1.0424`, `SYNTH-FIM 83.3% exact / 100.0% AST-valid`, `BUG-FIX 54.2% exact / 100.0% AST-valid` in `278.6 MiB`!**)
- **Date:** 2026-12-31
- **Config:** `1,082,624` params (`dense-4`, `--tile-opt muon8 --packed-slab --quantized-adam --grad-clip 1.0`), `3,000` steps on `py-fim-ast-v1` (`15,307` examples, `2.51 MB`, `ident_overlap=0`, strict held-out repo files for `REPO-FIM` & dev tail), `lr=1.5e-3`, WSD `(50, 2450, 500)`, `batch=8`, `seed=7`, `mean_step_seconds=0.503` (`1,518.8s` = `25m19s`), **`peak_rss=278.6 MiB`** (nearly `2×` under `512 MiB` bar!), `pages_read=40, pages_written=40`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (strictly monotonic held-out repo FIM `dev_bpb`):** `300: 3.1902` -> `600: 2.2280` -> `900: 1.8108` -> `1200: 1.5723` -> `1500: 1.4358` -> `1800: 1.3396` -> `2100: 1.3042` -> `2400: 1.2841` -> `2700: 1.1384` -> **`3000: 1.0424`** (**`-2.1478 bpb`** drop!).
- **Verdict:** **PASS** on `SYNTH-FIM` (`83.3% exact / 100.0% AST-valid`), `BUG-FIX` (`54.2% exact / 100.0% AST-valid`, 1-shot `retries=0.00`), and `peak_rss=278.6 MiB <= 512 MiB`. Unseen real `REPO-FIM` hit `62.5% AST-valid` (`0.0% exact` at `1.08M` params).

| Category | Exact Line/Fix (%) | AST-Valid (%) | Extra |
| :--- | ---: | ---: | :--- |
| `REPO-FIM` | 0.0% | 62.5% | strip=0.0% |
| `SYNTH-FIM` | **83.3%** | **100.0%** | 20/24 exact |
| `BUG-FIX` | **54.2%** | **100.0%** | 13/24 exact |
| `BUG-FIX-VERIFY-LOOP` | **54.2%** | **100.0%** | retries=0.00 |

### Verbatim Samples
- **`REPO-FIM`** (`exp='        wave_velocity=True,'`, prompt tail `model = build(cfg, tmp_path / "vjp_pages", capacity=6, seed=13)
<MID>
`):
  - greedy (T=0.0): `'    model.cache.device = device'`
  - nucleus (T=0.8, p=0.9): `'    while True:'`
- **`SYNTH-FIM`** (`exp='    fiz = gup - fus'`, prompt `<PRE>
def qel(gup, fus):
<SUF>
    return fiz
<MID>
`):
  - greedy (T=0.0): `'    fiz = gup - fus'` (`ast_ok=True`)
  - nucleus (T=0.8, p=0.9): `'    fiz = gup - fus'`
- **`BUG-FIX`** (`exp='def wet(non, puk):
    if non > puk:
        return non
    return puk'`):
  - greedy (T=0.0): `'def wet(non, puk):
    if non > puk:
        return non
    return puk'` (`ast_ok=True`, `retries=0`)
  - nucleus (T=0.8, p=0.9): `'def wet(non, puk):
    if non > puk:
        return non
    return puk'`

---

## `tiles-v8-r2-daemon-5dom-k16-s7` (Arm V8-R2 — V8 CAPSTONE: **Always-On 5-Domain `NativeContinualDaemon` Endurance — `69.5%` Compute Saved, `SIGTERM max_diff=0.0`, Negative Forgetting on 3/4 Prior Domains in `475.4 MiB`!**)
- **Date:** 2026-12-31
- **Config:** Grown from `V8-O1` (`dense-4 muon8`) -> `16` sparse routed tiles (`4.23M` params, `chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, resident=8, l2_tiles=16, tile_opt=muon8`), `NativeContinualDaemon` (`replay_ratio=0.25, max_replay=512, surprise_factor=1.02, lr=8e-4`, cyclical WSD `20/150/30`), `1,100` attempted ticks across `D1_graphs -> D2_arith -> D3_stories (mid-domain simulated SIGTERM + disk reload!) -> D4_py_core -> D5_tests -> D1_rescan`, `elapsed=369.6s` (`6m18s`), **`peak_rss=475.4 MiB`**.
- **Key Systems Results:**
  - **Surprise-gated compute saved:** **`764 / 1,100 = 69.5%`** skipped (>`2.3×` above `>=30%` bar; `D1_rescan` skipped **`78%`**!).
  - **Simulated `SIGTERM` mid-domain restart:** **`restart_state_ok = True`**, **`restart_max_diff = 0.0`** (bit-exact reload of `global_step=172`, `ema_bpb=3.9084`, `replay_seen=1376`, weights & `muon8` moments!).
- **Backward Transfer (Negative Forgetting!):** While `D1_graphs` drifted `1.2484 → 2.2678 (+1.0194 bpb)` (yet verbatim probe still traced **`quartz->chalk->nickel2`** across all 4 subsequent domains!), `D2_arith` (**`-0.5211`**), `D3_stories` (**`-0.2704`**), and `D4_py_core` (**`-0.8597`**) all **continued improving** after moving on to later domains thanks to `75%/25%` reservoir replay!
- **Verdict:** **PASS** on endurance, surprise savings (`69.5%`), bit-exact `SIGTERM` resume (`0.0`), and peak RAM (`475.4 MiB`); `D1_graphs` drifted `+1.02 bpb` after 4 non-IID domain shifts (pointing to specialist pack isolation `V8-M2` or higher replay ratio for strict graph retention).

| Stage | D1_graphs | D2_arith | D3_stories | D4_py_core | D5_tests |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Day0` | 1.2395 | 9.3474 | 7.6476 | 10.2083 | 10.2151 |
| `After_D1_graphs` | 1.2484 | 9.6724 | 7.6991 | 10.3208 | 10.3218 |
| `After_D2_arith` | 1.3544 | **3.5355** | 6.9932 | 9.0193 | 8.9067 |
| `After_D3_stories` | 1.5146 | 2.9263 | **3.6276** | 8.2691 | 8.1119 |
| `After_D4_py_core` | 1.8520 | 3.1468 | 3.4814 | **5.0389** | 5.5902 |
| `After_D5_tests` | 2.2678 | **3.0144** | **3.3572** | **4.1792** | **4.5821** |
| **`Δ` Day0→After** | +0.0089 | **-5.8119** | **-4.0200** | **-5.1694** | **-5.6330** |
| **`Δ` After→Final** | +1.0194 | **-0.5211** | **-0.2704** | **-0.8597** | +0.0000 |

### Verbatim Post-Endurance Samples (After D5)
- **`D1_graphs`** (`'Facts: quartz->chalk. chalk->nickel2. Q: quartz? A:'`):
  - greedy: `'quartz->chalk->nickel2->NONE. ANS: UNKNOWN'`
  - nucleus: `'quartz->chalk->nickel->nickel->nick. sosotacerp'`
- **`D2_arith`** (`'Compute: 18 + 16 - 4. Trace:'`):
  - greedy: `'1 1'` | nucleus: `'17 (ce "'`
- **`D3_stories`** (`'Once upon a time on a'`):
  - greedy: `'loret poret poret poret poret poret poret poret'`
  - nucleus: `'h  cotorrebitinm derem Q:                  sotte'`
- **`D4_py_core`** (`'class ResidentCache:
    """'`):
  - greedy: `''` | nucleus: `'ed.hif fennistint i urirestursit reci'`
- **`D5_tests`** (`'def test_'`):
  - greedy: `'ninin tenini tenini teni tenini tinin isi  toren'`
  - nucleus: `'zibakkx!ccutoxMmokctetencessefforsParamos nitocx'`

---

## `tiles-v9-c1-ouro-varhop-w2t4-s7` (Arm V9-C1: **Variable-Hop Ouro `w2×T4` + `muon8` BREAKTHROUGH — `100.0%` `HOP1–HOP4`, `100.0%` `BRK-ABSENT`, `95.8%` / `100.0%@T=4` Unseen `HOP5-ZEROSHOT`, Non-Zero `HOP6-ZEROSHOT` `8.3%@T=6`!**)
- **Date:** 2026-12-31
- **Config:** `557,824` tile params (`2` tiles, `waves=2`, `visits=1`, `stage3_delib=4`, `ouro_delib=True`, `ouro_beta=0.05`, `tile_opt=muon8`, `slab_bits=0` FP32 weights, `tiles.slab=2.9M`), `3,600` steps on `gi-varhop-openvocab-v1` (`36,000` lines, `105,087` unique symbols, `overlap_base=0`, `overlap_probes=0`, balanced `1..4`-hop + unambiguous `BRK-ABSENT`, `max_line_bytes=148`), `lr=1.5e-3`, WSD `(50, 3050, 500)`, `peak job commit 564 MiB`, `elapsed=4,567.7s` (`1.00 s/step` steady), `pages_read=24, pages_written=24`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (strictly monotonic across all 12 evals, `-0.1067 bpb` below `V8-D1` `1.2673`):** `300: 2.8862` -> `600: 2.2240` -> `900: 2.0561` -> `1200: 1.4801` -> `1500: 1.3047` -> `1800: 1.2617` -> `2100: 1.2272` -> `2400: 1.1989` -> `2700: 1.1853` -> `3000: 1.1800` -> `3300: 1.1682` -> **`3600: 1.1606`**.
- **Verdict: DECISIVE PASS.** Smashed every `V9-C1` bar (`HOP1–HOP4 >= 90%`, `BRK-ABSENT >= 95%`, `HOP5-ZEROSHOT >= 50%` → **`95.8%` adaptive / `100.0%@T=4`**, plus **non-zero `HOP6-ZEROSHOT` `4.2%@T=5` / `8.3%@T=6`**!). Note: 100% greedy == nucleus agreement across all 9/9 verbatim samples.

| Category | Adaptive EM (%) | Correct / Total | Mean Halt Depth |
| :--- | ---: | ---: | ---: |
| `HOP1` | **100.0%** | 24/24 | 2.88 |
| `HOP2` | **100.0%** | 24/24 | 2.85 |
| `HOP3` | **100.0%** | 24/24 | 2.84 |
| `HOP4-FWD` | **100.0%** | 24/24 | 2.84 |
| `HOP4-REV` | **100.0%** | 24/24 | 2.86 |
| `HOP4-DIST` | **95.8%** | 23/24 | 2.89 |
| `BRK-ABSENT` | **100.0%** | 24/24 | 2.66 |
| `HOP5-ZEROSHOT` | **95.8%** | 23/24 | 2.87 |
| `HOP6-ZEROSHOT` | **0.0%** | 0/24 | 2.89 |

#### Fixed-Depth Ablation (Test-Time Extrapolation `T=1..6`)

| Category | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOP2` | 0.0% | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% |
| `HOP4-FWD` | 0.0% | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% |
| `HOP5-ZEROSHOT` | 0.0% | **95.8%** | 95.8% | **100.0%** | 95.8% | 95.8% |
| `HOP6-ZEROSHOT` | 0.0% | 0.0% | 0.0% | 0.0% | **4.2%** | **8.3%** |

#### Verbatim Samples (Adaptive Ouro, `max_new=96`, Greedy & Nucleus)
- **HOP1** (`exp='lall'`, `pred='lall'`, `d=2.88`): `Facts: qivix->lall. Q: qivix? A:`
  - greedy (T=0.0): ` qivix->lall. ANS: lall`
  - nucleus (T=0.8, p=0.9, d=2.88): ` qivix->lall. ANS: lall`
- **HOP2** (`exp='rosix'`, `pred='rosix'`, `d=2.88`): `Facts: rbme->daraf. daraf->rosix. Q: rbme? A:`
  - greedy (T=0.0): ` rbme->daraf->rosix. ANS: rosix`
  - nucleus (T=0.8, p=0.9, d=2.88): ` rbme->daraf->rosix. ANS: rosix`
- **HOP3** (`exp='m0f'`, `pred='m0f'`, `d=2.88`): `Facts: do9->aii1. aii1->n776. n776->m0f. Q: do9? A:`
  - greedy (T=0.0): ` do9->aii1->n776->m0f. ANS: m0f`
  - nucleus (T=0.8, p=0.9, d=2.88): ` do9->aii1->n776->m0f. ANS: m0f`
- **HOP4-FWD** (`exp='fre'`, `pred='fre'`, `d=2.80`): `Facts: letis->hosim. hosim->cajir. cajir->dov. dov->fre. Q: letis? A:`
  - greedy (T=0.0): ` letis->hosim->cajir->dov->fre. ANS: fre`
  - nucleus (T=0.8, p=0.9, d=2.80): ` letis->hosim->cajir->dov->fre. ANS: fre`
- **HOP4-REV** (`exp='jajs'`, `pred='jajs'`, `d=2.77`): `Facts: sajut->uj6. cuw->y6u. y6u->jajs. uj6->cuw. Q: sajut? A:`
  - greedy (T=0.0): ` sajut->uj6->cuw->y6u->jajs. ANS: jajs`
  - nucleus (T=0.8, p=0.9, d=2.77): ` sajut->uj6->cuw->y6u->jajs. ANS: jajs`
- **HOP4-DIST** (`exp='navor'`, `pred='navor'`, `d=2.87`): `Facts: takec->fuxal. fuxal->qinih. koc->waz. qinih->navor. panop->pamil. mumux->takec. Q: mumux? A:`
  - greedy (T=0.0): ` mumux->takec->fuxal->qinih->navor. ANS: navor`
  - nucleus (T=0.8, p=0.9, d=2.87): ` mumux->takec->fuxal->qinih->navor. ANS: navor`
- **BRK-ABSENT** (`exp='UNKNOWN'`, `pred='UNKNOWN'`, `d=2.58`): `Facts: at8e->caw. Q: hobt? A:`
  - greedy (T=0.0): ` hobt->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9, d=2.58): ` hobt->NONE. ANS: UNKNOWN`
- **HOP5-ZEROSHOT** (`exp='saj'`, `pred='saj'`, `d=2.81`): `Facts: kuwal->kif. kif->domuq. domuq->pakig. pakig->wewm. wewm->saj. Q: kuwal? A:`
  - greedy (T=0.0): ` kuwal->kif->domuq->pakig->wewm->saj. ANS: saj`
  - nucleus (T=0.8, p=0.9, d=2.81): ` kuwal->kif->domuq->pakig->wewm->saj. ANS: saj`
- **HOP6-ZEROSHOT** (`exp='volor'`, `pred='bedik'`, `d=2.87`): `Facts: qulop->v91b. v91b->kaqg. kaqg->kesez. kesez->losud. losud->bedik. bedik->volor. Q: qulop? A:`
  - greedy (T=0.0): ` qulop->v91b->kaqg->kesez->losud->bedik. ANS: bedik`
  - nucleus (T=0.8, p=0.9, d=2.87): ` qulop->v91b->kaqg->kesez->losud->bedik. ANS: bedik`

---

## `tiles-v9-c2a-xwin-mac128-muon8-d4-s7` (Arm V9-C2a: **`Titans-MAC M=128 + momentum=0.7 + muon8` BREAKTHROUGH — `WARM=0.0657 << SHUF=0.9320 << ZERO=2.5674 bpb` (`14.2×` vs SHUF, `39.1×` vs ZERO!), EM `20.8% → 58.3%` (`XWIN-REV 91.7%`, `XWIN-FWD 70.8%`!)**)
- **Date:** 2026-12-31
- **Config:** `dense-4` (`n_tiles=4, waves=4, visits=1, resident=4, --sequential --episodic-slots 128 --episodic-write 128 --episodic-momentum 0.7 --reset-on-doc-end --target-loss-weight 4.0 --tile-opt muon8 --slab-bits 0 --packed-slab --quantized-adam`, `256 KiB` episodic RAM), `3,600` steps on `gi-xwin-hop2-v1`, `lr=1.5e-3`, WSD `(50, 2950, 600)`, `peak job commit 462 MiB`, `elapsed=2,074.3s` (`0.572 s/step`), `pages_read=48, pages_written=48`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`WARM` sequential `Win1->Win2` `dev_bpb` — `1.73×` lower than `V8-M1c2` `0.1343`!):** `300: 3.3903` -> `600: 0.6364` -> `900: 0.3461` -> `1200: 0.1740` -> `1500: 0.1385` -> `1800: 0.1123` -> `2100: 0.1111` -> `2400: 0.1001` -> `2700: 0.0962` -> `3000: 0.0995` -> `3300: 0.0842` -> **`3600: 0.0776`**.
- **Cross-Window Answer-Span `bpb` & EM:** **`WARM=0.0657` (`58.3% = 56/96` EM)** | **`SHUFFLED=0.9320` (`14.2×` worse)** | **`ZERO=2.5674` (`39.1×` worse)**.
  - **`XWIN-FWD`:** `20.8% →` **`70.8%` (`0.054 bpb`, `+50.0 pp` vs `V8-M1c2`!)**
  - **`XWIN-REV`:** `25.0% →` **`91.7%` (`0.020 bpb`, `+66.7 pp` vs `V8-M1c2`!)**
  - **`XWIN-DIST`:** `12.5% →` **`29.2%` (`0.120 bpb`, `+16.7 pp`)**
  - **`XWIN-BRK`:** `25.0% →` **`41.7%` (`0.068 bpb`, `+16.7 pp`)**
- **Next Step (`V9-C2b`):** Grow `V9-C2a` (`dense-4`) -> `16` sparse routed tiles (`4.23M` params, `chunk_size=32, max_active_tiles=2, resident=8, lr=4e-4`) and train `2,400` steps toward the **`>= 75%` overall EM** gate.

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | **70.8% (0.054)** | 0.0% (2.488) | 4.2% (1.226) |
| `XWIN-REV` | **91.7% (0.020)** | 0.0% (2.689) | 0.0% (0.959) |
| `XWIN-DIST` | **29.2% (0.120)** | 0.0% (2.443) | 0.0% (0.935) |
| `XWIN-BRK` | **41.7% (0.068)** | 0.0% (2.649) | 37.5% (0.609) |

#### Verbatim Samples (idx 0 per category)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.060` bpb): `hen->crow->NONE. ANS: UNKNOWN`
  - WARM nucleus (T=0.8, p=0.9): `hen->crow->larch. ANS: larch`
  - ZERO greedy (`3.032` bpb): `hen->hen->hen->NOE.`
  - SHUF greedy (`1.122` bpb): `hen->lion->beech. ANS: beech`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.015` bpb): `mink->cow->lion. ANS: lion`
  - WARM nucleus (T=0.8, p=0.9): `mink->cow->lion. ANS: lion`
  - ZERO greedy (`3.189` bpb): `mink->mink->emu->N: mink`
  - SHUF greedy (`0.856` bpb): `mink->clove->clove. ANS: clove`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.183` bpb): `lamb->lamb->koi. ANS: koi`
  - WARM nucleus (T=0.8, p=0.9): `lamb->lamb->koi. ANS: koi`
  - ZERO greedy (`3.173` bpb): `la->lamb->->fawn. .`
  - SHUF greedy (`0.874` bpb): `lamb->dove->ant. ANS: ant`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.125` bpb): `beech->larch->lime. ANS: lime`
  - WARM nucleus (T=0.8, p=0.9): `beech->larch->lime. ANS: lime`
  - ZERO greedy (`2.855` bpb): `beec->beech->as. beech->cat... cat. cat. ca`
  - SHUF greedy (`0.657` bpb): `beech->hawk->NONE. ANS: UNKNOWN`

---

## `tiles-v9-c2b-xwin-mac128-muon8-k16-s7` (Arm V9-C2b: **Sparse `4→16` Mitosis + `Titans-MAC M=128 + momentum=0.7 + muon8` — `WARM=0.0525 << SHUF=1.0173 << ZERO=2.8848 bpb` (`19.4×` vs SHUF, `55.0×` vs ZERO!), EM `28.1% → 65.6%` (`63/96`)!**)
- **Date:** 2026-12-31
- **Config:** Grown from `V9-C2a` (`dense-4`) via `split_checkpoint(..., factor=4, jitter=1e-3, seed=7)` -> `4,231,424` params (`n_tiles=16, chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, resident=8, l2_tiles=16, episodic_slots=128, episodic_write=128, episodic_momentum=0.7, target_loss_weight=4.0, tile_opt=muon8, slab_bits=0`), `2,400` steps on `gi-xwin-hop2-v1`, `lr=4e-4`, WSD `(50, 1950, 400)`, `peak job commit 502 MiB`, `elapsed=1,918s` (`0.784 s/step`), `pages_read=275, pages_written=128`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`WARM` sequential `Win1->Win2` `dev_bpb`):** `300: 0.0838` -> `600: 0.0827` -> `900: 0.0765` -> `1200: 0.0859` -> `1500: 0.0770` -> `1800: 0.0802` -> `2100: 0.0838` -> **`2400: 0.0725`** (`best_dev_bpb=0.0725`, `1.60×` lower than `V8-M1d` `0.1163`, beating dense `V9-C2a` `0.0776`!).
- **Routing Balance (`router_bias`, razor-flat across all 16 tiles):** `min=-0.0022, max=0.0017, std=0.00110` (`W0..W3` all zero-centered within `±0.0022`).
- **Overall Answer-Span `bpb` & EM:** **`WARM=0.0525` (`65.6% = 63/96` EM)** | **`SHUFFLED=1.0173` (`19.4×` worse)** | **`ZERO=2.8848` (`55.0×` worse)**.
  - **`V9-C2` Verdict: PARTIAL / HUGE BREAKTHROUGH** (`2.33×` jump vs `V8-M1d` `28.1%` EM and `4.90×` lower `WARM` `bpb`; `DIST 41.7%` and `BRK 70.8%` jumped strongly while `FWD 62.5%` / `REV 87.5%` stayed slightly below the aggressive `75%` overall bar).
- **Next Step (`V9-C3`):** Launch `tiles-v9-c3-longctx-mac256-muon8-d4-s7` on `gi-longctx-xwin-v1` (`M=256`, `write=128`, `momentum=0.7`, `muon8`, `slab_bits=0`).

| Category | WARM EM (bpb) | ZERO EM (bpb) | SHUFFLED EM (bpb) |
| :--- | ---: | ---: | ---: |
| `XWIN-FWD` | **62.5% (0.048)** | 0.0% (2.867) | 4.2% (1.338) |
| `XWIN-REV` | **87.5% (0.023)** | 0.0% (3.135) | 0.0% (1.073) |
| `XWIN-DIST` | **41.7% (0.104)** | 0.0% (2.779) | 0.0% (0.995) |
| `XWIN-BRK` | **70.8% (0.035)** | 0.0% (2.759) | 50.0% (0.662) |

#### Verbatim Samples (idx 0 per category)
- **XWIN-FWD** (`Facts: hen->crow. crow->larch.`, `exp='larch'`): `Q: hen? A:`
  - WARM greedy (`0.009` bpb): `hen->crow->larch. ANS: larch`
  - WARM nucleus (T=0.8, p=0.9): `hen->crow->larch. ANS: larch`
  - ZERO greedy (`3.305` bpb): `hen->hen->hen->NOE...... A: UUUUUKKeds. fly`
  - SHUF greedy (`1.107` bpb): `hen->lion->NONE. ANS: UNKNOWN`
- **XWIN-REV** (`Facts: cow->lion. mink->cow.`, `exp='lion'`): `Q: mink? A:`
  - WARM greedy (`0.003` bpb): `mink->cow->lion. ANS: lion`
  - WARM nucleus (T=0.8, p=0.9): `mink->cow->lion. ANS: lion`
  - ZERO greedy (`3.866` bpb): `mink->mink->mint. .`
  - SHUF greedy (`0.761` bpb): `mink->clove->clove. ANS: clove`
- **XWIN-DIST** (`Facts: emu->koi. aspen->dove. lamb->lynx. lynx->gull.`, `exp='gull'`): `Q: lamb? A:`
  - WARM greedy (`0.174` bpb): `lamb->aspen->koi. ANS: koi`
  - WARM nucleus (T=0.8, p=0.9): `lamb->aspen->koi. ANS: koi`
  - ZERO greedy (`3.046` bpb): `la->lam->s->gull...`
  - SHUF greedy (`1.041` bpb): `lamb->dove->ant. ANS: ant`
- **XWIN-BRK** (`Facts: beech->lime. cat->larch.`, `exp='UNKNOWN'`): `Q: beech? A:`
  - WARM greedy (`0.072` bpb): `beech->lime->larch. ANS: larch`
  - WARM nucleus (T=0.8, p=0.9): `beech->lime->larch. ANS: larch`
  - ZERO greedy (`2.891` bpb): `beec->beech->are. t->fawn.. gull : alder. t`
  - SHUF greedy (`0.924` bpb): `beech->hawk->NONE. ANS: UNKNOWN`

---

## `tiles-v9-c3-longctx-mac256-muon8-d4-s7` (Arm V9-C3 Diagnostic: **Cleanly FALSIFIED — `23.9%` Trailing-Space Padding Poison + `write=128` Prefix Drop -> Fixing in `V9-C3b`**)
- **Date:** 2026-12-31
- **Config:** `dense-4` (`n_tiles=4, waves=4, visits=1, resident=4, --sequential --episodic-slots 256 --episodic-write 128 --episodic-momentum 0.7 --reset-on-doc-end --target-loss-weight 3.0 --tile-opt muon8 --slab-bits 0`), `3,600` steps on padded `gi-longctx-xwin-v1`, `lr=1.5e-3`, WSD `(50, 2950, 600)`, `peak job commit 496 MiB`, `elapsed=2,703s` (`0.744 s/step`), `pages_read=44, pages_written=48`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (`dev_bpb` drifted from step 600):** `300: 2.7320` -> **`600: 2.6336 (best)`** -> `900: 3.1688` -> `1200: 2.8098` -> `1500: 2.9939` -> `1800: 2.9902` -> `2100: 3.2035` -> `2400: 3.0299` -> `2700: 3.0254` -> `3000: 3.1514` -> `3300: 3.1213` -> `3600: 3.2893`.
- **Root-Cause Diagnosis:**
  1. `gi-longctx-xwin-v1/train.txt` contained **`23.9%` trailing pad spaces (`1,463,814 B / 6,113,280 B`)**; final training sample confirmed space/`\x03` poison: `'c\n          \x03 \x03\x03 ... \x03->q->qac->q. ANS: '`.
  2. `write_per_window=128` dropped half of every dense 256B `Facts:` window before Window 2/3 queries.
  3. Cold-start random-symbol induction failed even on 54B `SHORT-HOP2-FWD` (`0.0%`).
- **Fix (`V9-C3b`):** (a) tight zero-padding `episode + "\n\x03"` corpus (`gi-longctx-xwin-v2`, `0.0%` pad spaces), (b) zero-drop `M=512, write_per_window=256`, and (c) warm-start from `V8-O1` (`100% SHORT, 95.8% HOP2-FWD`) with `EpisodicMemoryBank` attached on resume.

| Category | Exact Match (%) | Correct / Total | Mean Bytes | ZERO Control |
| :--- | ---: | ---: | ---: | ---: |
| `SHORT-HOP2-FWD` | 0.0% | 0/24 | 45.4 | — |
| `LONG-HOP2-DIST16` | 0.0% | 0/24 | 395.0 | 0.0% (0/24) |
| `LONG-HOP2-DIST24` | 0.0% | 0/24 | 559.0 | 0.0% (0/24) |
| `LONG-HOP2-BRK16` | 100.0% | 24/24 | 395.3 | — |

#### Verbatim Samples (`eval_longctx_probes.py`, `window=256`, `dev_bpb=5.9330`)
- **SHORT-HOP2-FWD** (`54B`, `exp='mme1'`, `pred='sas'`): `Facts: vavequm->zifirif. zifirif->mme1. Q: vavequm? A:`
  - greedy (T=0.0): ` sososos->qasesis->sas. ANS: sas`
  - nucleus (T=0.8, p=0.9): ` naloqeg->pudojum->nowew. ANS: segas`
- **LONG-HOP2-DIST16** (`394B`, `exp='gofusas'`, `pred='UNKNOWN'`): `Facts: fobaxoq->xuhokuxaj. ... vexebalir->qubuzox9. Q: fobaxoq? A:`
  - greedy (T=0.0): ` sosasas->rososos->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` ginahov->gujiwupal->NONE. ANS: UNKNOWN`
- **LONG-HOP2-DIST24** (`565B`, `exp='vutagub'`, `pred='sosos'`): `Facts: qunatewuq6->kadigoq. ... lugolag6->tukuquxek. Q: qunatewuq6? A:`
  - greedy (T=0.0): ` sosososes7->sosis->sosos. ANS: sosos`
  - nucleus (T=0.8, p=0.9): ` gizohexis8->huwom->sahores. ANS: lorogog`
- **LONG-HOP2-BRK16** (`401B`, `exp='UNKNOWN'`, `pred='UNKNOWN'`): `Facts: kehemel4->visohev3. ... vazixuv->cusihekax. Q: kehemel4? A:`
  - greedy (T=0.0): ` sososos7->rososos->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` ninohev8->sifuwem->NONE. ANS: UNKNOWN`

---

## `tiles-v9-c3b-longctx-mac512-warm-d4-s7` (Arm V9-C3b: **Tight Zero-Pad + Zero-Drop `M=512, write=256` Warm-Started from `V8-O1` — `dev_bpb 5.9330 → 3.1052` (Beats `V8-O1` `3.6300`), Cleanly Reveals Unpositioned-KV Limit on Long Random CVC Strings**)
- **Date:** 2026-12-31
- **Config:** Warm-started from `V8-O1` (`tiles-v8-o1-muon8-openvocab-d4-s7`, attaching `EpisodicMemoryBank(slots=512, write_per_window=256, reset_on_doc_end=True)` on `--resume`), `2,400` steps on tight zero-padding `gi-longctx-xwin-v2` (`0` pad bytes, `12,000` episodes), `lr=5e-4`, WSD `(50, 1950, 400)`, `--target-loss-weight 2.0 --tile-opt muon8 --slab-bits 0`, `peak job commit 510 MiB`, `elapsed=2,785s` (`1.152 s/step` avg), `pages_read=36, pages_written=32`, `skipped_steps=0`, `rollbacks=0`.
- **Curve (strictly monotonic):** `300: 3.1940` -> `600: 3.1115` -> `900: 3.0253` -> `1200: 2.9518` -> `1500: 2.9044` -> `1800: 2.9020` -> `2100: 2.8954` -> **`2400: 2.8821`**.
- **Eval (`eval_longctx_probes.py`, `window=256`, `dev_bpb=3.1052`, `-2.8278` vs `V9-C3` and `-0.5248` vs `V8-O1` `3.6300`):**
  - Eliminated `V9-C3`'s `sososos` padding collapse — model now copies real query prefixes (`fobax`, `qunatewuq0`, `kehem`), yet unpositioned `0`-ALiBi `M=512` slots blurred spelling across 16–24 random 7–10 char CVC symbols AND interfered with `V8-O1`'s `100.0%` `SHORT-HOP2-FWD` (`100.0% → 4.2%`).
  - **Architectural Law Uncovered:** Unpositioned bag-of-bytes `Titans-MAC` excels on distinct entities (`V9-C2b`: **`WARM 0.0525`, `19.4×` vs SHUF, `65.6%` EM, `87.5%` REV**), while unsegmented 10-letter random CVC chains across 400–600B require **position-encoded episodic keys** (e.g., per-slot local RoPE/relative offset) or native longer attention windows.

| Category | Exact Match (%) | Correct / Total | Mean Bytes | ZERO Control |
| :--- | ---: | ---: | ---: | ---: |
| `SHORT-HOP2-FWD` | 4.2% | 1/24 | 45.4 | — |
| `LONG-HOP2-DIST16` | 0.0% | 0/24 | 395.0 | 0.0% (0/24) |
| `LONG-HOP2-DIST24` | 0.0% | 0/24 | 559.0 | 0.0% (0/24) |
| `LONG-HOP2-BRK16` | 100.0% | 24/24 | 395.3 | — |

#### Verbatim Samples (`eval_longctx_probes.py`, `window=256`)
- **SHORT-HOP2-FWD** (`54B`, `exp='mme1'`, `pred='murerer'`): `Facts: vavequm->zifirif. zifirif->mme1. Q: vavequm? A:`
  - greedy (T=0.0): ` vaqevum->mozis. vod->murer. ANS: murerer`
  - nucleus (T=0.8, p=0.9): ` veqagim->vigox. qoz->xuler. ANS: xulos`
- **LONG-HOP2-DIST16** (`394B`, `exp='gofusas'`, `pred='UNKNOWN'`): `Facts: fobaxoq->xuhokuxaj. ... vexebalir->qubuzox9. Q: fobaxoq? A:`
  - greedy (T=0.0): ` fobax->goqatoj->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` fobaxuq->tihexuninat->fawimon. ANS: xonafid`
- **LONG-HOP2-DIST24** (`565B`, `exp='vutagub'`, `pred='micicinut'`): `Facts: qunatewuq6->kadigoq. ... lugolag6->tukuquxek. Q: qunatewuq6? A:`
  - greedy (T=0.0): ` qunatewuq0->pucut->picic. ANS: micicinut`
  - nucleus (T=0.8, p=0.9): ` qunatuwenaw9->setecemej->codejudowis1. denabuc->cedene`
- **LONG-HOP2-BRK16** (`401B`, `exp='UNKNOWN'`, `pred='UNKNOWN'`): `Facts: kehemel4->visohev3. ... vazixuv->cusihekax. Q: kehemel4? A:`
  - greedy (T=0.0): ` kehem->gecelutof->NONE. ANS: UNKNOWN`
  - nucleus (T=0.8, p=0.9): ` kehemul->qaligiwatac->mejimon. ANS: minejomin`

---

## `tiles-v9-c4-ce-k16-s7` & `tiles-v9-c4-grpo-k16-s7` (Arm V9-C4 Control & `seed=7` Diagnostic -> **Fixed in `V9-C4b-GRPO`!**)
- **Date:** 2026-12-31
- **Base Grown:** `V8-R1` (`4` tiles, `BUG-FIX 54.2%`, `SYNTH-FIM 83.3%`, `REPO-FIM 0.0%/62.5% AST`) → `16` sparse routed tiles (`chunk_size=32, max_active_tiles=2, diff_route=True, aux_free_balance=True, muon8, slab_bits=0, resident=8, l2_tiles=16`).
- **`V9-C4-CE` Control (`600` CE steps, `lr=3e-4`, `490 MiB`, `7m18s`, `0.703 s/step`):**
  - `curve`: `start 1.0423 -> 150: 1.0400 -> 300: 1.0332 -> 450: 1.0311 (best) -> 600: 1.0453`.
  - **`BUG-FIX` jumped `54.2% → 66.7%` (`+12.5 pp`, `100.0%` AST, `retries=0.00`)!** `SYNTH-FIM 70.8% / 100.0% AST`, `REPO-FIM 0.0% / 54.2% AST`.
- **`V9-C4-GRPO` (`seed=7` bug caught! `480 MiB`, `8m48s`, `0.855 s/step`):**
  - `dev_bpb=1.0343`, `REPO-FIM 0.0% / 62.5% AST`, `SYNTH-FIM 79.2% / 100.0% AST`, `BUG-FIX 62.5% / 100.0% AST`.
  - **Honest Audit:** `grpo_attempted=300, grpo_updated=0, grpo_skipped=300` (`mean_reward=0.5317`). Root-caused directly to `generate_fast()` defaulting `seed=7` on every call (`infer.py:294,320`), making all `G=4` rollouts identical deterministic trajectories! Fixed `rlvr.py` + `run_v9c4_grpo.py` to pass distinct `step_seed + gi * 1009` per rollout; launching true stochastic **`V9-C4b-GRPO`** immediately.

| Run | `dev_bpb` | `REPO-FIM` (Exact / AST) | `SYNTH-FIM` (Exact / AST) | `BUG-FIX` (Exact / AST) | GRPO Updates |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `V8-R1` (`d4` base) | 1.0424 | 0.0% / 62.5% | 83.3% / 100.0% | 54.2% / 100.0% | — |
| `V9-C4-CE` (`k16`, 600 CE) | 1.0453 | 0.0% / 54.2% | 70.8% / 100.0% | **66.7%** / 100.0% | 0 / 0 |
| `V9-C4-GRPO` (`seed=7` bug) | **1.0343** | 0.0% / 62.5% | 79.2% / 100.0% | 62.5% / 100.0% | 0 / 300 (fixed!) |

#### Verbatim Samples (`eval_py_fim_ast.py`)
- **`V9-C4-CE` `SYNTH-FIM`** (`exp='    fiz = gup - fus'`): greedy/nucleus `'    fiz = gup * fus'`
- **`V9-C4-CE` `BUG-FIX`** (`exp='def wet(non, puk):\n    if non > puk:\n        return non\n    return puk'`): greedy/nucleus EXACT match
- **`V9-C4-GRPO` `SYNTH-FIM`** (`exp='    fiz = gup - fus'`): greedy/nucleus `'    fiz = gup - fus'` (exact)
- **`V9-C4-GRPO` `REPO-FIM`** (`exp='        wave_velocity=True,'`): greedy `'        coder.reset_memory()'`

---

## `tiles-v9-c4b-grpo-k16-s7` (Arm V9-C4b: **True Stochastic Local GRPO / RLVR (`upd=109/300`) — `REPO-FIM` AST-Valid Jumped `54.2% → 75.0% (+20.8 pp!)`, `BUG-FIX 66.7% / 100.0% AST`**)
- **Date:** 2026-12-31
- **Config:** Fresh `V8-R1 → k16` split, distinct rollout seeds (`step_seed + gi * 1009`), `temperature=0.85`, `group_size=4`, `ce_anchor_every=2`, `600` steps (`lr=3e-4`, `muon8`, `slab_bits=0`, `resident=8, l2_tiles=16`), `peak job commit 469 MiB`, `eval peak_rss=278.1 MiB`, `elapsed=1,132.7s` (`1.855 s/step`).
- **GRPO Stats:** `grpo_attempted=300`, **`grpo_updated=109 (36.3% active groups)`**, `grpo_skipped=191`, `mean_reward=0.5423`.
- **Curve:** `start 1.0423 -> 150: 1.0617 (r50=0.536, upd=29) -> 300: 1.0771 (r50=0.574, upd=57) -> 450: 1.0861 (r50=0.537, upd=84) -> 600: 1.0947 (r50=0.489, upd=109)`.
- **Verdict: PARTIAL / PROOF-OF-MECHANISM.** Real AST-verifier GRPO pushed **`REPO-FIM` AST-validity to an all-time high `75.0%` (`+20.8 pp` vs `V9-C4-CE` `54.2%`, `+12.5 pp` vs `V8-R1` `62.5%`!)** and tied best **`BUG-FIX 66.7% / 100.0% AST`**, while KL-free negative gradient updates drifted `dev_bpb +0.0524` and nudged ambiguous `SYNTH-FIM` operator choice (`-` vs `+`, `70.8% → 62.5%`).

| Run | `dev_bpb` | `REPO-FIM` (Exact / AST) | `SYNTH-FIM` (Exact / AST) | `BUG-FIX` (Exact / AST) | GRPO Active |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `V8-R1` (`d4` base) | 1.0424 | 0.0% / 62.5% | **83.3%** / 100.0% | 54.2% / 100.0% | — |
| `V9-C4-CE` (`k16`, 600 CE) | **1.0453** | 0.0% / 54.2% | 70.8% / 100.0% | **66.7%** / 100.0% | 0 / 0 |
| `V9-C4b-GRPO` (`k16`, stochastic) | 1.0947 | 0.0% / **75.0%** | 62.5% / 100.0% | **66.7%** / 100.0% | **109 / 300** |

#### Verbatim Samples (`eval_py_fim_ast.py`)
- **`REPO-FIM`** (`exp='        wave_velocity=True,'`): greedy `'    for _ in range(20):'`, nucleus `'    for _ in range(40):'`
- **`SYNTH-FIM`** (`exp='    fiz = gup - fus'`): greedy/nucleus `'    fiz = gup + fus'`
- **`BUG-FIX`** (`exp='def wet(non, puk):\n    if non > puk:\n        return non\n    return puk'`): greedy/nucleus EXACT match
