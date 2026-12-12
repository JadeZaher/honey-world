# Research program: far lookup (from 2026-12-11)

Owner decisions (grilling 2026-12-11):
- **Centre:** far lookup — make cue transfer survive past 32 B, honestly measured.
- **GPU order:** hexweave control/replicate queue → honey-world arms 9–11 → next gated hexweave arm.
- **Evidence bar:** a claim enters the ledger or a paper only with ≥2 seeds, a matched-exposure
  baseline and a shuffle/unpaired control, effect > 2× seed spread. One seed = PARTIAL.
- **Autonomy:** full (runs, code incl. Rust core, findings, papers); report afterwards.

## Where we stand
| Question | Status |
|---|---|
| Does mix20 teach animal cues at 4–6 B? | PARTIAL, 1 seed (+1.34 vs +0.24 plain) |
| Is it pairing, or just exposure to cue text? | unpaired control running |
| Is the 32 B cliff from log_spans pooling? | FALSIFIED (nopool95) |
| story-360 mirrored families | never off chance in any run |

## Phase A — settle the mix20 claim (running, ~4.5 h)
Queue `hexweave-gpu/work/core-runs/queue-20261211.ps1`: unpaired s7 → cue s11 → plain s11, 393k anchors each.
Gate: cue beats plain AND unpaired at 4–6 B animal on both seeds by >2× spread → mix20 claim CONFIRMED;
else retract to "exposure effect" or "noise".

**Result 2026-12-12 (unpaired s7):** unpaired ≈ paired at every gap (animal 4 B +0.92 vs +1.34,
10 B +0.79 vs +0.42, 24 B +0.36 vs +0.14). The "mix20 teaches cues" claim is **retracted**: the gain over
plain comes from extra exposure to the probe words, not from paired cue→target examples. cue-s2/plain-s2 still run
to measure seed spread. Consequence for C: the near-range effect is real vs plain but not caused by pairing, so
Phase C arms must beat an unpaired control, not just plain.

**Result 2026-12-12 (cue s11):** the paired mix on seed 11 gives animal 4 B +0.47, 6 B −0.57, 10 B −0.44,
against +1.34 / +1.01 / +0.42 on seed 7. Seed-to-seed spread at 4–10 B is about 1 bit, which swamps every
between-arm difference measured so far, including the exposure effect. Consequences:
- 20 pairs per gap cell is too few; cue-gap needs ≥60 pairs/cell or more seeds before any near-range claim.
- No mix20 claim of any kind passes the evidence bar. Plain s11 (running) gives the baseline spread.
- Phase C keeps the no-training diagnostics first (far-row masking at eval, attention mass by distance),
  since they are measured on fixed checkpoints and do not depend on seed noise in training.

**60-pair re-probe (2026-12-12):** the seed gap is training variance, not probe noise. At 60 pairs/cell,
animal 6 B is +0.96±0.17 (s7) vs −0.51±0.18 (s11); 10 B +0.27 vs −0.39. Seed 11 shows a small positive
48 B cell (+0.15±0.03, 38/60) that seed 7 lacks (−0.05±0.02). The unpaired s7 profile matches paired s7.
A 2-seed bar is therefore the minimum; arms that differ by less than ~1 bit at 4–10 B are indistinguishable.
(Plain hz-follow 60-pair probe failed to locate a file; plain-s2 will supply the baseline.)

**Plain s11 (60 pairs):** animal 4 B +0.10±0.13, **6 B −0.58±0.09**, 10 B +0.11±0.07, ≥24 B ≈0; pronoun ≈0
everywhere. The 6 B dip seen in cue s11 (−0.51) is a property of the seed-11 training stream, not of the mix.
Seed-matched paired-minus-plain, animal 4/6/10 B: s11 +0.31/+0.07/−0.50; s7 (plain at 20 pairs) +1.08/+1.02/+0.22.
**Phase A verdict:** mix20 does not reliably teach cue use; any gain is seed-dependent and confined to ≤10 B.

## Phase A2 — owner direction 2026-12-12: more steps per anchor + flower corpora
- **Gap found:** sweep training takes exactly one local step per tile per anchor; `replay` is refused
  under sweep (`connected_route.rs:74`) and in any case averages into one step.
- **wave_passes K** (being built): repeat each tile-order wave's forward/backward K times on the same
  windows, later passes reading weights updated by earlier ones. Arms: K=1 vs K=4 at equal anchors,
  plus K=4 at 393k/4 anchors (equal compute), 2 seeds each.
- **Flower corpora** (being built): tinystories + wiki + 4 synthetic cue families, gaps log-uniform
  8–512 B, cross-pollinated (cue in one source's span, decision in another's; re-reference across
  episodes), with an unpaired twin. Arms: flower-cross vs flower-cross-unpaired, K=1 and K=4.
- Read-out: cue-gap at 60 pairs/cell vs plain and unpaired; pass bar unchanged.

## Phase B result (2026-12-12): arms 9–11, shared-symbol split
| arm | ID acc / both / eff | OOD h=3 acc / both / eff |
|---|---|---|
| arm9 baseline | 49.2% / 32 / −0.17 | 54.7% / 39 / +0.23 |
| arm10 StepJEPA | 48.0% / 22 / −0.14 | 46.1% / 18 / −0.25 |
| arm11 StepJEPA shuffled | 48.0% / 23 / −0.35 | 50.4% / 33 / −0.10 |
Train answer loss falls to ~0.11 while held-out combinations stay at chance: the model memorises seen
combinations and does not bind variables. StepJEPA adds nothing over baseline. Next: a byte LM head
(text generation + next-byte loss) as arm12, since the answer-only loss gives too little signal.

## Phase B — honey-world arms 9–11 (shared-symbol split)
Baseline / StepJEPA / StepJEPA-shuffled. Gate: StepJEPA beats both on held-out combinations over 2 seeds.

## Phase C — what limits far lookup (only if A confirms a near effect)
Hypotheses, one arm each plus seed replicate, all probed with cue-gap vs the matched plain:
1. **Data:** the corpus has no far pairs that pay off — long-gap mix with gap-uniform 8–256 B cues.
2. **Credit horizon:** `memory_lag` 32 → 128 (does credit reach far rows?).
3. **Landmark spacing:** log_spans width rule `(dist/16).max(1)` → `/64` (finer far rows).
4. **Repeat-anchor lookup** (owner 2026-12-04 idea) — design + review before running.
Stop rule: an arm that shows nothing past 32 B on its first seed is not replicated.

## Phase D — papers
Paper 2 numbers re-derived from receipts only after A–C; Paper 3 waits for a measured MXFP4 run.

## Operating rules
Launch queues detached (`Start-Process`), never as a Claude background shell (memory reaper).
Owner STOP only; never kill the trainer. `STOP-QUEUE` file halts a queue between runs.
