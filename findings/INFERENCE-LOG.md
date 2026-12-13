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

## Pending
- Flower runs (8 finished, seeds 7 and 11): cue-gap 60-pair probes running, then `sample_quality`
  (`hexweave-gpu/work/probes/inference-<run>-<checkpoint>.json`).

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

