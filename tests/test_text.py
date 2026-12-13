"""Byte-text flows: tiny corpus -> train -> cue-gap score -> generate; dev tail is never sampled."""
import json
from pathlib import Path

import numpy as np
import pytest

from honey_world import cue_gap
from honey_world.config import RunConfig, TextConfig, TrainConfig
from honey_world.model import StepJEPAConfig
from honey_world.text_data import ByteCorpus
from honey_world.text_train import run_text


def _corpus_file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    words = [b"the cat sat ", b"a girl ran ", b"Lily hurt herself. ", b"sun was warm \x03"]
    path = tmp_path / "train.txt"
    path.write_bytes(b"".join(words[i] for i in rng.integers(0, 4, 4000)))
    return path


def test_dev_tail_is_never_sampled(tmp_path: Path) -> None:
    body = bytes(np.random.default_rng(0).integers(0, 200, 9_800, dtype=np.uint8))
    path = tmp_path / "train.txt"
    path.write_bytes(body + bytes([255]) * 200)  # the last 2% is marked 0xFF; no train byte is 0xFF
    corpus = ByteCorpus.from_path(path, window=64)
    assert corpus.dev_start == len(body)
    rng = np.random.default_rng(1)
    assert all(int(corpus.sample_batch(rng, 16).max()) < 255 for _ in range(500))  # incl. windows ending at the edge
    assert int(corpus.dev_windows(100).min()) == 255  # dev windows come only from the tail
    with pytest.raises(ValueError):
        ByteCorpus.from_path(tmp_path / "heldout.txt", window=64)


@pytest.mark.parametrize("jepa_weight", [0.0, 0.5])
def test_text_run_trains_scores_pairs_and_generates(tmp_path: Path, jepa_weight: float, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = RunConfig(
        name=f"t{jepa_weight}",
        model=StepJEPAConfig(vocab_size=257, d_model=32, n_heads=2, n_layers=1, max_seq_len=256, lm_head=True),
        train=TrainConfig(steps=6, batch_size=4, jepa_weight=jepa_weight, lm_weight=1.0, device="cpu"),
        text=TextConfig(path=str(_corpus_file(tmp_path)), window=256, probe_pairs=2, dev_windows=4, max_new=12),
    )
    report = run_text(cfg, out_dir=tmp_path / "run", probe_dir=tmp_path / "probes")
    assert np.isfinite(report["dev_bpb"]) and report["curve"][-1]["step"] == 6
    families = set(report["cue_gap"])
    assert "gap_pronoun_002" in families and "gap_animal_128" in families
    assert all(np.isfinite(row["effect"]) for row in report["cue_gap"].values())
    record = json.loads((tmp_path / "probes" / f"inference-{cfg.name}.json").read_text(encoding="utf-8"))
    assert len(record["samples"]) == 5 and all(len(s["greedy"]) > 0 for s in record["samples"])
    assert (tmp_path / "run" / "cue-gap.json").is_file()


def test_cue_gap_summary_accepts_hexweave_style_scored_items() -> None:
    items = cue_gap.generate(gaps=(6,), pairs=3)
    scored = [{**i, "bits_good": 1.0, "bits_bad": 3.0} for i in items]  # model prefers good by 2 bits
    row = cue_gap.summarize(scored)["gap_pronoun_006"]
    assert row["pairs"] == 3 and row["effect"] == pytest.approx(2.0) and row["both_right"] == 3
