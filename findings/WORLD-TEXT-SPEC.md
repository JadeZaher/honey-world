---
type: spec
---
# World-text spec: byte-level StepJEPA on the flower corpora (2026-12-13)

Owner direction 2026-12-13: apply the flower-corpus method to honey-world so it trains on real text and produces readable
continuations, keeping the latent-step (JEPA) objective. Status tags: **[impl]** implemented and smoke-tested, **[plan]** not built.

## 1. Data [impl] (`src/honey_world/text_data.py`)
- Source: the public `train.txt` of a hexweave-gpu flower corpus, read by path (AGENTS.md rule 5 exception, nothing copied into git).
  Held-out files are refused by name. Documents are separated by byte 0x03.
- Vocabulary V = 257: ids 0-255 are bytes, 256 is PAD (used only for left-padding in scoring; never emitted).
- Training window: `W = 256` consecutive bytes at a seeded uniform start inside the train region. Dev split = the last 2% of
  the file; training starts satisfy `start + W <= dev_start`, so a dev byte is never in a training window. Dev bpb uses
  non-overlapping, evenly strided windows from the dev tail.

## 2. Objective [impl] (`text_train.text_losses`)
Spaces. Byte ids x in {0..255}^W; model state h_t in R^d (causal backbone, tied embedding); latent z_k in R^d.
Map. Let T = `rollout_steps` (2), K = `chunk` (16), P = W - T*K = 224. Context c = x[0:P]; chunks c_k = x[P+(k-1)K : P+kK], k=1..T.
- LM loss (both arms): L_lm = mean_t CE(softmax(h_t E^T / sqrt(d)), x_{t+1}) over all W-1 positions of the window (tied head).
- Latent rollout (existing `StepJEPAModel.rollout`): z_0 = h_{P-1}; for k=1..T the step token s_k = z_{k-1} + g(z_{k-1}) is
  appended after the context and z_k is the backbone state at that token, attending to the whole context and earlier steps.
- Target: y_k = normalise( stop_grad EMA-encoder(c_k)[last byte] ), the EMA copy of the backbone (decay 0.99) reading chunk
  c_k alone (positions 0..K-1). So z_k must predict the representation of the *next K bytes*, not the bytes themselves.
- JEPA loss: L_jepa = mean_k [ 1 - cos(z_k, y_k) + 0.1 * mean_j relu(1 - std_batch(z_k)_j) ] (cosine plus VICReg-style variance
  floor; AGENTS rule 4). Covariance decorrelation and contrastive negatives are **[plan]**.
- Total: L = L_lm + lambda * L_jepa with lambda = `jepa_weight` (0.5). The matched baseline is the same config with
  `jepa_weight = 0` (no rollout, no EMA): identical data stream, seed, steps, batch, LM loss (AGENTS rule 2). It is matched in
  steps and tokens, not FLOPs; the JEPA arm does about 3 extra context forwards per step.
- `shuffle_control=true` permutes targets across the batch (control for the JEPA arm) [impl, not in the 8 configs].
Limitation (honest). The latents influence the LM only through shared backbone weights; no byte is decoded *from* z_k. Latent-
conditioned decoding (LM loss on chunk bytes after the step tokens, as the symbolic arm does) is **[plan]**.

## 3. Evaluation [impl] (`cue_gap.py`, `text_eval.py`)
- `cue_gap.generate(gaps, pairs)` re-implements the hexweave mirrored-twin construction (pronoun and animal, gaps 2..128 B,
  60 pairs per cell by default); the first 20 pairs per cell equal hexweave's. Items carry `bits_good`/`bits_bad`.
- `text_eval.score_items` returns -log2 P(continuation | preamble, DOC_END, context) summed over bytes. The preamble is the
  first plain training document, left-truncated so the whole sequence fits the 256-byte window. Effect = mean over a twin pair
  of (bits_bad - bits_good); `summarize` also accepts hexweave-scored item lists.
- `dev_bits_per_byte`: mean next-byte CE in bits on dev windows. Reference bars: unigram floor 4.414, matched-exposure bigram 3.31.
- Differences from hexweave's instrument: window is 256 B (hexweave 4095 B) so the preamble is short; model sees one byte at
  a time through attention only (no memory). Compare effect-by-gap shapes, not absolute dev bpb.

## 4. Inference record [impl] (`text_infer.py`)
After each run: greedy and nucleus (top-p 0.9, T 0.8, seed 1) continuations of the four fixed prompts and one 512-byte train (mid-train offset)
prompt, saved to `work/probes/inference-<run>.json` and printed; the verdict goes in `INFERENCE-LOG.md` (rule 8).

## 5. Planned, not built
Latent-conditioned byte decoding; covariance/contrastive anti-collapse; FLOP-matched baseline; longer windows; GPU runs.
