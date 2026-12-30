"""Bit-exact step-level resumeability invariant tests (Arm V7-R0)."""
from __future__ import annotations

from pathlib import Path

import torch

from honey_world.tiles.checkpoint import load
from honey_world.tiles.continual import ContinualConfig
from honey_world.tiles.model import TilesConfig
from honey_world.tiles.train import train


def _make_corpus(path: Path) -> str:
    chunk = (
        "Once upon a time in a quiet valley, oak->elm. elm->ash. "
        "Q: oak? A: oak->elm->ash. ANS: ash\n"
        "def add(a, b):\n    return a + b\n"
        "Facts: fir->ivy. ivy->koi. Q: fir? A: fir->ivy->koi. ANS: koi\n"
    )
    path.write_text(chunk * 400, encoding="utf-8")
    return str(path)


def _assert_models_bit_equal(dir_a: Path, dir_b: Path, n_tiles: int) -> None:
    model_a = load(dir_a, capacity=n_tiles, packed_slab=True)
    model_b = load(dir_b, capacity=n_tiles, packed_slab=True)
    sd_a, sd_b = model_a.core.state_dict(), model_b.core.state_dict()
    assert sd_a.keys() == sd_b.keys()
    for name in sd_a:
        assert torch.equal(sd_a[name], sd_b[name]), f"core mismatch on {name}"
    store_a, store_b = model_a.cache.store, model_b.cache.store
    assert store_a is not None and store_b is not None
    for idx in range(n_tiles):
        assert store_a.has(idx) == store_b.has(idx), f"tile {idx} presence mismatch"
        if store_a.has(idx):
            ta = model_a.cache.get(idx).state_dict()
            tb = model_b.cache.get(idx).state_dict()
            for name in ta:
                assert torch.equal(ta[name], tb[name]), f"tile {idx} mismatch on {name}"


def test_resume_exact_random_with_replay(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path / "corpus.txt")
    cfg = TilesConfig(d_model=32, ffn_mult=2, n_tiles=4, visits=2, n_heads=2, alibi=True)
    c_cfg = ContinualConfig(replay_capacity=16, replay_ratio=0.25)
    dir_a, dir_b = tmp_path / "straight", tmp_path / "resumed"

    rep_a = train(
        cfg, corpus, steps=10, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_a, eval_every=5, save_every=5,
        sample_bytes=0, packed_slab=True, quantized_adam=True, continual_cfg=c_cfg,
    )
    train(
        cfg, corpus, steps=5, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_b, eval_every=5, save_every=5,
        sample_bytes=0, packed_slab=True, quantized_adam=True, continual_cfg=c_cfg,
    )
    rep_b = train(
        cfg, corpus, steps=10, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_b, eval_every=5, save_every=5,
        sample_bytes=0, resume=True, packed_slab=True, quantized_adam=True, continual_cfg=c_cfg,
    )

    assert len(rep_a["curve"]) == len(rep_b["curve"]) == 2
    assert rep_a["curve"][-1]["dev_bpb"] == rep_b["curve"][-1]["dev_bpb"]
    _assert_models_bit_equal(dir_a, dir_b, cfg.n_tiles)


def test_resume_exact_sequential(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path / "corpus.txt")
    cfg = TilesConfig(d_model=32, ffn_mult=2, n_tiles=4, visits=2, n_heads=2, alibi=True)
    dir_a, dir_b = tmp_path / "seq_straight", tmp_path / "seq_resumed"

    rep_a = train(
        cfg, corpus, steps=8, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_a, eval_every=4, save_every=4,
        sample_bytes=0, sequential=True, packed_slab=True, quantized_adam=True,
    )
    train(
        cfg, corpus, steps=4, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_b, eval_every=4, save_every=4,
        sample_bytes=0, sequential=True, packed_slab=True, quantized_adam=True,
    )
    rep_b = train(
        cfg, corpus, steps=8, batch=4, resident=2, lr=1e-3, seed=7,
        device=torch.device("cpu"), root=dir_b, eval_every=4, save_every=4,
        sample_bytes=0, sequential=True, resume=True, packed_slab=True, quantized_adam=True,
    )

    assert len(rep_a["curve"]) == len(rep_b["curve"]) == 2
    assert rep_a["curve"][-1]["dev_bpb"] == rep_b["curve"][-1]["dev_bpb"]
    _assert_models_bit_equal(dir_a, dir_b, cfg.n_tiles)
