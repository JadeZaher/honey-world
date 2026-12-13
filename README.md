# Honey World

**Step-Level Joint-Embedding Latent Reasoning (StepJEPA) grounded in Hexweave's empirical binding discipline.**

Honey World synthesizes two lines of work:
1. **StepJEPA** ([arXiv:2611.40377](https://arxiv.org/html/2611.40377v1)): a unified causal backbone (<1% extra parameters) that performs multi-step reasoning in latent space via a step-level JEPA transition loss, adaptive halting, and on-demand step decoding.
2. **Hexweave empirical lessons (Dec 2026):**
   - **Surface-token gradient dilution:** Byte-level CE on natural stories spends >98% of its gradient on local spelling/grammar, drowning <0.5% entity-binding transitions ~200:1 (`1.6721` bpb at 1.05M anchors still scored `30/60` chance on mirrored pairs, whereas the exact same architecture scored `10/10` at 4 B and `9/10` at 60 B on clean synthetic cue-binding corpora).
   - **Loss alone does not prove binding:** Lowering bpb (or JEPA transition MSE) can reflect topic/prior smoothing while dropping fine-grained entity bindings (`Lily` vs `Tony`).
   - **Mandatory probe discipline:** Every training run is gated on **mirrored-twin entity/logic probes** (cue effect in bits, `|blind|` prior, and `both`-correct rate) plus a **matched shuffled-target control**, with all inference outputs persisted to `work/probes/` and printed.

## Quickstart

```powershell
# Run flow tests (backbone, JEPA anti-collapse, adaptive halting, mirrored-twin probe)
pytest -q

# Fast smoke run on synthetic multi-step mirrored-twin reasoning (CPU or CUDA)
python -m honey_world.train --steps 200 --device cpu
```

## Layout

- [AGENTS.md](AGENTS.md) — Working contract & experimental discipline
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — StepJEPA + Hexweave synthesis & anti-collapse design
- `src/honey_world/model.py` — Unified causal backbone + JEPA predictor + EMA target encoder + adaptive halting head
- `src/honey_world/tasks.py` — Multi-step mirrored-twin deductive & entity-binding generator (disjoint train/eval vocabularies)
- `src/honey_world/probes.py` — Mirrored-twin cue-effect, `|blind|` prior, and halting-depth evaluator (persists JSON + prints)
- `src/honey_world/train.py` — Bounded trainer with matched `--shuffle-control` support
- `tests/test_flow.py` — End-to-end flow tests through public seams

## Layout fix (prompt padding)

Before commit "consistent prompt layout", batches right-padded prompts and appended latent steps after the padding, so train saw (prompt, PAD..., z_1..z_t) while decode saw (prompt, z_1..z_t). Now prompts are left-aligned (`left_align` in `src/honey_world/model.py`), pad slots are masked from attention, positions count real tokens only, and pads are excluded from the prompt LM loss and z_0. This changes training numerics for every arm; arm results recorded earlier are pre-fix and not directly comparable.

## Byte-text runs (2026-12-13)
See `findings/WORLD-TEXT-SPEC.md`. Smoke: `PYTHONPATH=src python -m honey_world.text_train --config configs/text_stepjepa_lm_cross_s7.json --steps 300`. All 8 runs: `powershell -File workun-text.ps1`.
