# Honey World Working Contract

1. **No loss-only claims.** Never claim a model learned reasoning or entity binding from CE loss or JEPA MSE alone. Every run must be evaluated with `honey_world.probes` on **disjoint-vocabulary mirrored twins** (reporting `cue_effect`, `|blind|`, `both_correct`, and `mean_halt_steps`).
2. **Matched controls.** Every new objective or architectural lever must be compared against a matched control (e.g., `--shuffle-control` or JEPA-off baseline) at identical compute.
3. **Always persist and print inference.** Save probe JSON and sample decoded trajectories under `work/probes/` and print them at the end of every run.
4. **Prevent latent collapse.** The JEPA transition loss must use an EMA target encoder (stop-gradient) plus variance/covariance regularization (VICReg-style) or contrastive negative twins so the predictor cannot collapse to topic averages.
5. **Isolated workspace.** All runtime artifacts live under ignored `work/`. Never import weights, data, secrets, or Git history from sibling repos.
6. **Lean, modular code and flow tests.** Keep modules focused (<300 lines), functions concise, and tests modeling real end-to-end flows through public seams.
7. **Keep the textbook current (owner rule 2026-12-13).** `findings/textbook.html` (artifact "Honey textbook: from trits to flowers") covers hexweave, hexweave-gpu and honey-world. Whenever a result, retraction, new mechanism, formal definition, derived bound or corrected mistake lands, update the affected chapter in the same piece of work, commit and republish. Corrections are dated and stay visible. Every number cites file:line; items are tagged implemented, planned or speculative; new terms get a formal glossary definition.
