"""End-to-end flow tests through honey_world public seams."""
from pathlib import Path
import json
import torch

from honey_world.model import StepJEPAConfig, StepJEPAModel
from honey_world.probes import evaluate_mirrored_twins
from honey_world.tasks import EVAL_CHAINS, EVAL_ENTITIES, TRAIN_CHAINS, TRAIN_ENTITIES, generate_twins
from honey_world.train import train_run


def test_train_and_eval_vocabularies_are_strictly_disjoint() -> None:
    assert set(TRAIN_ENTITIES).isdisjoint(EVAL_ENTITIES)
    train_words = {w for chain in TRAIN_CHAINS for w in chain}
    eval_words = {w for chain in EVAL_CHAINS for w in chain}
    assert train_words.isdisjoint(eval_words)


def test_stepjepa_train_and_probe_flow_persists_json(tmp_path: Path) -> None:
    res = train_run(steps=4, hops=2, jepa_weight=0.5, device_name="cpu", seed=7, out_dir=tmp_path)
    id_file = tmp_path / "stepjepa-id.json"
    ood_file = tmp_path / "stepjepa-ood.json"
    assert id_file.is_file() and ood_file.is_file()
    saved = json.loads(id_file.read_text(encoding="utf-8"))
    assert saved["pairs"] == 64
    assert 0.0 <= saved["accuracy"] <= 1.0
    assert saved["mean_halt_steps"] >= 1.0
    assert res["ood"]["max_steps"] == 3


def test_ema_target_encoder_stays_frozen_during_backward() -> None:
    cfg = StepJEPAConfig(d_model=32, n_heads=2, n_layers=1)
    model = StepJEPAModel(cfg)
    twins = generate_twins("train", count=4, hops=2, seed=1)
    out = evaluate_mirrored_twins(model, twins, max_steps=2, device=torch.device("cpu"))
    assert out["pairs"] == 4
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
