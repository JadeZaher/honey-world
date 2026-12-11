# Honey World Findings Ledger

This folder tracks every empirical experiment across `hexweave`, `hexweave-gpu`, and `honey-world` under one research discipline:

1. **No loss-only claims:** Every run is recorded with its held-out `dev_bpb` / `ans_loss` **and** its mirrored-twin binding probes (`story-360-v5`, `cue-gap`, or disjoint-vocab `honey_world.probes`).
2. **Matched controls:** Active hypotheses are paired against matched shuffled-target or baseline controls at identical compute.
3. **Explicit verdicts:** Each experiment is marked `PROVEN`, `PARTIAL`, `FALSIFIED`, or `IN_PROGRESS` with exact measured numbers.

## Index

- [EXPERIMENTS-2026-12.md](EXPERIMENTS-2026-12.md) — Complete December 2026 cross-repo ledger (Horizon targets, Per-tile heads, 1.05M exposure scaling, Synthetic 4 B / 60 B capability proofs, Order-4 emphasis, 5%/20% disjoint mixtures, and StepJEPA A/B/C baseline).
