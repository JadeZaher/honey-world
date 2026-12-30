"""Tests for Arm V7-D: Target-Span Loss Weighting & Grouped 4-View Contrastive Graph Micro-Batching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from honey_world.tiles.model import Core, TilesConfig
from honey_world.tiles.train import train


def test_target_loss_weight_identity_and_span_gradient_ratio() -> None:
    cfg = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2)
    core = Core(cfg, seed=7)
    text = b"Facts: oak->elm. elm->ash. Q: oak? A: oak->elm->ash. ANS: ash\nNext line."
    tokens = torch.tensor([list(text)], dtype=torch.long)

    torch.manual_seed(0)
    logits_base = torch.randn(1, tokens.size(1), cfg.vocab_size, requires_grad=True)
    loss_default = core.loss(logits_base, tokens)
    loss_w1 = core.loss(logits_base, tokens, target_loss_weight=1.0)
    assert torch.equal(loss_default, loss_w1)

    logits_1 = logits_base.detach().clone().requires_grad_(True)
    core.loss(logits_1, tokens, target_loss_weight=1.0).backward()
    g1 = logits_1.grad[0].norm(dim=-1)

    logits_4 = logits_base.detach().clone().requires_grad_(True)
    core.loss(logits_4, tokens, target_loss_weight=4.0).backward()
    g4 = logits_4.grad[0].norm(dim=-1)

    a_pos = text.index(b"A: ") + 2  # logit index predicting first byte after "A: "
    nl_pos = text.index(b"\n") - 1  # logit index predicting "\n"
    prompt_ratio = (g4[:a_pos] / g1[:a_pos].clamp(min=1e-12)).mean().item()
    answer_ratio = (g4[a_pos : nl_pos + 1] / g1[a_pos : nl_pos + 1].clamp(min=1e-12)).mean().item()
    post_nl_ratio = (g4[nl_pos + 1 : -1] / g1[nl_pos + 1 : -1].clamp(min=1e-12)).mean().item()

    assert answer_ratio > prompt_ratio * 3.5
    assert abs(answer_ratio / prompt_ratio - 4.0) < 1e-4
    assert abs(post_nl_ratio - prompt_ratio) < 1e-4


def test_train_contrastive_quads_and_resume_exact(tmp_path: Path) -> None:
    corpus_path = tmp_path / "mini.txt"
    sample_line = "Facts: oak->elm. elm->ash. Q: oak? A: oak->elm->ash. ANS: ash\n"
    corpus_path.write_text(sample_line * 400, encoding="utf-8")

    quads = np.full((16, 4, 256), 10, dtype=np.uint8)
    views = [
        b"Facts: oak->elm. elm->ash. Q: oak? A: oak->elm->ash. ANS: ash\n",
        b"Facts: elm->ash. oak->elm. Q: oak? A: oak->elm->ash. ANS: ash\n",
        b"Facts: oak->elm. fir->ivy. elm->ash. koi->owl. Q: oak? A: oak->elm->ash. ANS: ash\n",
        b"Facts: oak->elm. fir->ivy. Q: oak? A: oak->elm->NONE. ANS: UNKNOWN\n",
    ]
    for qi in range(16):
        for vi, v in enumerate(views):
            quads[qi, vi, : len(v)] = np.frombuffer(v, dtype=np.uint8)
    quads_path = tmp_path / "contrastive_quads.npy"
    np.save(quads_path, quads)

    cfg = TilesConfig(d_model=32, n_tiles=4, visits=2, ffn_mult=2)
    dev = torch.device("cpu")

    root_full = tmp_path / "full"
    rep_full = train(
        cfg, str(corpus_path), steps=6, batch=6, resident=2, lr=1e-3, seed=11,
        device=dev, root=root_full, eval_every=3, sample_bytes=0, save_every=3,
        target_loss_weight=3.0, contrastive_quads_path=str(quads_path),
    )

    root_res = tmp_path / "resumed"
    train(
        cfg, str(corpus_path), steps=3, batch=6, resident=2, lr=1e-3, seed=11,
        device=dev, root=root_res, eval_every=3, sample_bytes=0, save_every=3,
        target_loss_weight=3.0, contrastive_quads_path=str(quads_path),
    )
    rep_res = train(
        cfg, str(corpus_path), steps=6, batch=6, resident=2, lr=1e-3, seed=11,
        device=dev, root=root_res, eval_every=3, sample_bytes=0, save_every=3,
        resume=True, target_loss_weight=3.0, contrastive_quads_path=str(quads_path),
    )

    assert len(rep_full["curve"]) == 2
    assert len(rep_res["curve"]) == 2
    assert rep_full["curve"][-1]["dev_bpb"] == rep_res["curve"][-1]["dev_bpb"]
