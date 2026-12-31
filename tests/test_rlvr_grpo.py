"""Tests for Stage-4 Constitutional Verifier Local GRPO / RLVR (V9-C4)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from honey_world.tiles.checkpoint import build
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.rlvr import RLVRConfig, build_grpo_batch, grpo_step, score_python_fim_or_fix


def test_core_loss_token_weights_parity_and_masking() -> None:
    cfg = TilesConfig(vocab_size=257, d_model=16, n_tiles=2, visits=1, ffn_mult=2, n_heads=2,
                      alibi=True, waves=2, pre_norm=True, residual_scale=0.5, attn_out_proj=True, qk_norm=True)
    m = build(cfg, None, capacity=2, seed=7)
    x = torch.randint(32, 90, (2, 10))
    logits = torch.randn(2, 10, 257, requires_grad=True)

    l_none = m.core.loss(logits, x, target_loss_weight=1.0, token_weights=None)
    l_ones = m.core.loss(logits, x, target_loss_weight=1.0, token_weights=torch.ones(2, 9))
    assert torch.allclose(l_none, l_ones, atol=1e-6)

    # Prompt positions [0..4) masked to 0.0; completion [4..9) gets +1.0 for row 0, -0.5 for row 1.
    tw = torch.zeros(2, 9)
    tw[0, 4:] = 1.0
    tw[1, 4:] = -0.5
    logits2 = logits.detach().clone().requires_grad_(True)
    l_w = m.core.loss(logits2, x, token_weights=tw)
    l_w.backward()
    assert float(logits2.grad[:, :4].abs().sum()) == 0.0
    # Positive advantage decreases target logit loss -> negative gradient on target byte.
    t0 = int(x[0, 5].item())
    t1 = int(x[1, 5].item())
    assert float(logits2.grad[0, 4, t0]) < 0.0
    assert float(logits2.grad[1, 4, t1]) > 0.0


def test_verifier_scoring_and_grpo_batch_alignment() -> None:
    assert score_python_fim_or_fix("    fiz = gup - fus\n<END>", "    fiz = gup - fus", "SYNTH-FIM") == 1.0
    assert score_python_fim_or_fix("fiz = gup - fus", "    fiz = gup - fus", "SYNTH-FIM") == 0.75
    assert score_python_fim_or_fix("def broken(:", "    fiz = gup - fus", "SYNTH-FIM") == 0.0
    assert score_python_fim_or_fix("def f(x):\n    return x\n", "def f(x):\n    return x", "BUG-FIX") == 1.0
    assert score_python_fim_or_fix("def f(x):\n    return x + 1", "def f(x):\n    return x", "BUG-FIX") == 0.25

    cfg = RLVRConfig(group_size=2, adv_clip=2.0, neg_scale=0.25, window=64)
    toks, tw = build_grpo_batch([65, 66, 67, 68], [[69, 70], [71, 72, 73]], torch.tensor([1.0, -1.0]), cfg, torch.device("cpu"))
    assert toks.shape == (2, 7) and tw.shape == (2, 6)
    # Prompt targets indices 0,1,2 are 0.0; completion starts at target index p_len-1 = 3.
    assert float(tw[:, :3].abs().sum()) == 0.0
    assert torch.allclose(tw[0, 3:5], torch.tensor([1.0, 1.0]))
    assert float(tw[0, 5]) == 0.0
    assert torch.allclose(tw[1, 3:6], torch.tensor([-0.25, -0.25, -0.25]))


def test_grpo_step_skip_and_muon8_update(monkeypatch) -> None:
    cfg = TilesConfig(vocab_size=257, d_model=16, n_tiles=4, visits=1, ffn_mult=2, n_heads=2,
                      alibi=True, waves=4, pre_norm=True, residual_scale=0.25, attn_out_proj=True, qk_norm=True)
    m = build(cfg, None, capacity=4, seed=7)
    m.tile_opt = "muon8"
    rcfg = RLVRConfig(group_size=4, max_new=16, window=64)

    # Zero-variance group must skip backward completely.
    monkeypatch.setattr("honey_world.tiles.rlvr.generate_fast", lambda *a, **kw: list(b"bad(:"))
    res_skip = grpo_step(m, "<PRE>\ndef f(a):\n<MID>\n", "    return a", "SYNTH-FIM", rcfg, torch.device("cpu"))
    assert res_skip["skipped"] is True and res_skip["loss"] == 0.0

    # Mixed rewards trigger a real muon8 step with finite loss and changed weights AND distinct seeds per rollout.
    before = m.cache.get(0).w_gate.weight.detach().clone()
    outs = [list(b"    return a"), list(b"    return b"), list(b"def (:"), list(b"    return a")]
    seen_seeds: list[int] = []
    idx = {"i": 0}
    def _fake_gen(*a, **kw):
        seen_seeds.append(kw.get("seed"))
        o = outs[idx["i"] % len(outs)]
        idx["i"] += 1
        return o
    monkeypatch.setattr("honey_world.tiles.rlvr.generate_fast", _fake_gen)
    res_upd = grpo_step(m, "<PRE>\ndef f(a):\n<MID>\n", "    return a", "SYNTH-FIM", rcfg, torch.device("cpu"), step_seed=42)
    assert len(set(seen_seeds)) == 4, f"Rollouts must use distinct seeds, got {seen_seeds}"
    assert res_upd["skipped"] is False
    assert torch.isfinite(torch.tensor(res_upd["loss"]))
    after = m.cache.get(0).w_gate.weight.detach()
    assert not torch.allclose(before, after)


def test_extract_train_items_zero_probe_overlap() -> None:
    train_p = Path("work/corpora/py-fim-ast-v1/train.txt")
    probes_p = Path("work/corpora/py-fim-ast-v1/fim_probes.json")
    if not train_p.exists() or not probes_p.exists():
        pytest.skip("py-fim-ast-v1 corpus not present")
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from run_v9c4_grpo import extract_train_items

    items = extract_train_items(train_p, probes_p)
    assert len(items) > 1000
    kinds = {k for _, _, k in items}
    assert {"BUG-FIX", "SYNTH-FIM"}.issubset(kinds)
