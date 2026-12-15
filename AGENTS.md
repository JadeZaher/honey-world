# Honey World Working Contract

1. **No loss-only claims.** Never claim a model learned reasoning or entity binding from CE loss or JEPA MSE alone. Every run must be evaluated with `honey_world.probes` on **disjoint-vocabulary mirrored twins** (reporting `cue_effect`, `|blind|`, `both_correct`, and `mean_halt_steps`).
2. **Matched controls.** Every new objective or architectural lever must be compared against a matched control (e.g., `--shuffle-control` or JEPA-off baseline) at identical compute.
3. **Always persist and print inference.** Save probe JSON and sample decoded trajectories under `work/probes/` and print them at the end of every run.
4. **Prevent latent collapse.** The JEPA transition loss must use an EMA target encoder (stop-gradient) plus variance/covariance regularization (VICReg-style) or contrastive negative twins so the predictor cannot collapse to topic averages.
5. **Isolated workspace.** All runtime artifacts live under ignored `work/`. Never import weights, data, secrets, or Git history from sibling repos.
   **Owner exception, 2026-12-13:** the public train split of the hexweave-gpu flower corpora may be read by path for text training; held-out files stay unread; nothing is copied into git.
   **Owner exception, 2026-12-14:** the public train split of the `wikitext` corpus in the sibling `hexweave` repo (`work/corpora/wikitext/train.txt`) may be read by path under the same conditions.
6. **Lean, modular code and flow tests.** Keep modules focused (<300 lines), functions concise, and tests modeling real end-to-end flows through public seams.
7. **Keep the textbook current (owner rule 2026-12-13).** `findings/textbook.html` (artifact "Honey textbook: from trits to flowers") covers hexweave, hexweave-gpu and honey-world. Whenever a result, retraction, new mechanism, formal definition, derived bound or corrected mistake lands, update the affected chapter in the same piece of work, commit and republish. Corrections are dated and stay visible. Every number cites file:line; items are tagged implemented, planned or speculative; new terms get a formal glossary definition.
8. **Record inference checks (owner rule 2026-12-13).** Every finished run gets a recorded inference check: raw samples saved under `work/probes/inference-<run>...` and an entry in `findings/INFERENCE-LOG.md` (prompt, verbatim sample, metrics, verdict). This covers hexweave-gpu runs too (`scripts/sample_quality.py` plus the cue-gap probe). A run without a log entry is not finished. Any report on a run, to the owner or in a summary, prints the prompt and verbatim samples inline; a path or a metric alone is not enough.

9. **Run training under the cap (owner direction 2026-12-14).** Start text runs with `python -m honey_world.bounded --config <json> [...]`, not with `text_train` directly.

## Bounded runs (`src/honey_world/bounded.py`)

Each run is started as a child of a Windows job object whose commit limit is the memory cap (default 3.5 GiB; a CUDA
training process commits about 2.8 GiB before it trains). A process that passes the cap fails on its own allocation.
Each run also has a wall limit (default 4 hours) and uses at most 4 CPU threads. A run is refused, and
`bounded-refused.json` is written, unless free physical memory covers the cap plus a 2 GiB floor and the CUDA device
has 1 GiB free. A run with a `bounded-start.json` but no `bounded-end.json` is refused as still running; delete the
start file to rerun an interrupted run. `work/runs/STOP` stops the queue before the next run and ends the current
one within 5 seconds. Per-run records are `bounded-start.json` and `bounded-end.json` (exit code, elapsed time, peak
commit) in the run dir. Runs with a `report.json` are skipped, so the command can be relaunched.

## Flower pipeline (`src/honey_world/flowers.py`)

`python -m honey_world.flowers --name X [--train]` builds a flower corpus under `work/corpora/X` with the sibling
`hexweave-gpu` builder (`scripts/honey_flower_corpus.py`, run with that repo as its working directory), writes one text
config per seed (`configs/X_s<seed>.json`) and, with `--train`, runs them through `honey_world.bounded`. Options cover the
training size (`--train-bytes`), the density of cue episodes (`--cue-share`), the text sources (`--source`), the control
corpus (`--unpaired`) and the loss (`--jepa-weight 0` or `0.5`). An existing corpus folder is reused, not rebuilt; use a
new name to rebuild. Flower families live in the sibling repo's `honey_flower_families.py` (four built in). `--families <json>`
adds declared families at build time; the format is `configs/flower-families.example.json`: per family a name, a `cues`
object mapping cue words to answer words, and cue and decision templates containing `{cue}` and `{answer}`. Reading the sibling's story and mixed-Wikipedia training files through the builder is covered by the
2026-12-13 and 2026-12-14 owner exceptions; held-out files are copied unread.
