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
