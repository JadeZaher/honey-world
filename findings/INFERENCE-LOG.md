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
