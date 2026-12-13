"""Byte-text evaluation: dev bits-per-byte and continuation bits for cue-gap pairs (WORLD-TEXT-SPEC section 3)."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .model import StepJEPAModel
from .text_data import DOC_END, PAD_ID, ByteCorpus


@torch.no_grad()
def dev_bits_per_byte(model: StepJEPAModel, corpus: ByteCorpus, windows: int, device: torch.device, batch: int = 32) -> float:
    """Mean next-byte cross-entropy in bits over non-overlapping dev-tail windows."""
    was_training = model.training
    model.eval()
    data = corpus.dev_windows(windows)
    total, count = 0.0, 0
    for i in range(0, len(data), batch):
        x = data[i : i + batch].to(device)
        h = model.backbone.forward_embeddings(model.backbone.tok_emb(x))
        logits = model.lm_logits(h[:, :-1])
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
    model.train(was_training)
    return total / count / math.log(2)


def _sequence(preamble: bytes, context: str, continuation: str, limit: int) -> tuple[list[int], int]:
    """Left-truncated [preamble, DOC_END, context, continuation] ids and the continuation length."""
    body = list(context.encode()) + list(continuation.encode())
    if len(body) > limit:
        raise ValueError("item does not fit the model window")
    return (list(preamble) + [DOC_END] + body)[-limit:], len(continuation.encode())


@torch.no_grad()
def score_items(model: StepJEPAModel, items: list[dict], preamble: bytes, device: torch.device, batch: int = 64) -> list[dict]:
    """Copies of `items` with bits_good / bits_bad = -log2 P(continuation | preamble, context), summed over bytes."""
    was_training = model.training
    model.eval()
    jobs = [(i, key) for i in range(len(items)) for key in ("good", "bad")]
    bits = {}
    for start in range(0, len(jobs), batch):
        part = jobs[start : start + batch]
        seqs = [_sequence(preamble, items[i]["context"], items[i][key], model.cfg.max_seq_len) for i, key in part]
        width = max(len(ids) for ids, _ in seqs)
        x = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
        for row, (ids, _) in enumerate(seqs):
            x[row, width - len(ids) :] = torch.tensor(ids)  # left pad; the backbone masks and re-bases positions
        pad_count = torch.tensor([width - len(ids) for ids, _ in seqs]).to(device)
        x = x.to(device)
        h = model.backbone.forward_embeddings(model.backbone.tok_emb(x), pad_count)
        logp = F.log_softmax(model.lm_logits(h[:, :-1]), dim=-1).gather(2, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        for row, ((i, key), (_, cont)) in enumerate(zip(part, seqs)):
            bits[(i, key)] = -logp[row, -cont:].sum().item() / math.log(2)
    model.train(was_training)
    return [{**item, "bits_good": bits[(i, "good")], "bits_bad": bits[(i, "bad")]} for i, item in enumerate(items)]
