"""End-to-end flow tests through honey_world public seams."""
from pathlib import Path
import json
import pytest
import torch

from honey_world.config import RunConfig, TaskConfig, TrainConfig
from honey_world.model import StepJEPAConfig, StepJEPAModel
from honey_world.probes import evaluate_mirrored_twins
from honey_world.queue import run_queue
from honey_world.tasks import (
    EVAL_CHAINS,
    EVAL_ENTITIES,
    TRAIN_CHAINS,
    TRAIN_ENTITIES,
    _symbol_pool,
    generate_procedural_twins,
    generate_twins,
)
from honey_world.train import train_run


def test_train_and_eval_vocabularies_are_strictly_disjoint() -> None:
    assert set(TRAIN_ENTITIES).isdisjoint(EVAL_ENTITIES)
    train_words = {w for chain in TRAIN_CHAINS for w in chain}
    eval_words = {w for chain in EVAL_CHAINS for w in chain}
    assert train_words.isdisjoint(eval_words)
    assert set(_symbol_pool("train")).isdisjoint(_symbol_pool("eval"))


def test_shared_split_holds_out_combinations_not_symbols() -> None:
    train = generate_procedural_twins("train", count=4096, hops=2, seed=7, split_mode="shared")
    evals = generate_procedural_twins("eval", count=128, hops=2, seed=107, split_mode="shared")
    words = lambda twins: {w for t in twins for p in (t.prompt_a, t.prompt_b) for w in p.replace(".", " .").replace("?", " ?").split()}
    assert words(evals) <= words(train)  # every eval symbol has a trained embedding row
    train_prompts = {p for t in train for p in (t.prompt_a, t.prompt_b)}
    assert not any(p in train_prompts for t in evals for p in (t.prompt_a, t.prompt_b))


def test_stepjepa_train_and_probe_flow_persists_json(tmp_path: Path) -> None:
    res = train_run(steps=4, hops=2, jepa_weight=0.5, device_name="cpu", seed=7, out_dir=tmp_path)
    id_file = tmp_path / "probe-id.json"
    ood_file = tmp_path / "probe-ood.json"
    report_file = tmp_path / "report.json"
    assert id_file.is_file() and ood_file.is_file() and report_file.is_file()
    saved = json.loads(id_file.read_text(encoding="utf-8"))
    assert saved["pairs"] == 64
    assert 0.0 <= saved["accuracy"] <= 1.0
    assert saved["mean_halt_steps"] >= 1.0
    assert res["ood"]["max_steps"] == 3


def test_config_driven_queue_runs_procedural_and_skips_completed(tmp_path: Path) -> None:
    cfg = RunConfig(
        name="smoke-proc",
        model=StepJEPAConfig(d_model=32, n_heads=2, n_layers=1),
        task=TaskConfig(mode="procedural", hops=2, train_pairs=16, eval_pairs=8),
        train=TrainConfig(steps=3, batch_size=4, jepa_weight=0.5, contrastive_weight=0.5, device="cpu"),
    )
    cfg_path = tmp_path / "smoke.json"
    cfg.to_json(cfg_path)
    runs_dir = tmp_path / "runs"
    rep1 = run_queue([cfg_path], out_root=runs_dir)
    assert len(rep1) == 1 and (runs_dir / "smoke-proc" / "report.json").is_file()
    # Second invocation skips already-completed run cleanly
    rep2 = run_queue([cfg_path], out_root=runs_dir)
    assert rep2[0]["elapsed_seconds"] == rep1[0]["elapsed_seconds"]


def test_ema_target_encoder_stays_frozen_during_backward() -> None:
    cfg = StepJEPAConfig(d_model=32, n_heads=2, n_layers=1)
    model = StepJEPAModel(cfg)
    twins = generate_twins("train", count=4, hops=2, seed=1)
    out = evaluate_mirrored_twins(model, twins, max_steps=2, device=torch.device("cpu"))
    assert out["pairs"] == 4
    assert all(not p.requires_grad for p in model.target_encoder.parameters())


def test_tied_lm_head_trains_saves_and_generates(tmp_path: Path) -> None:
    from honey_world.generate import load_run

    def build(lm: bool) -> RunConfig:
        return RunConfig(
            name="lm-smoke",
            model=StepJEPAConfig(vocab_size=512, d_model=32, n_heads=2, n_layers=1, lm_head=lm),
            task=TaskConfig(mode="procedural", tokenizer="symbol", hops=2, train_pairs=16, eval_pairs=8),
            train=TrainConfig(steps=3, batch_size=4, jepa_weight=0.5, lm_weight=1.0 if lm else 0.0, save=lm, device="cpu"),
        )

    torch.manual_seed(0)
    assert sum(p.numel() for p in StepJEPAModel(build(True).model).parameters()) == sum(
        p.numel() for p in StepJEPAModel(build(False).model).parameters()
    )  # tied head adds no parameters
    from honey_world.train import run_from_config

    rep = run_from_config(build(True), out_dir=tmp_path)
    assert 0.0 < rep["final_loss"]["lm"] < 100.0
    assert (tmp_path / "model.pt").is_file()
    _, model = load_run(tmp_path)
    prompt = torch.tensor([[5, 6, 7, 8]])
    assert model.generate(prompt, max_new=5, temperature=1.0).shape == (1, 5)
    steps = model.decode_latent_steps(prompt, max_steps=2, max_tokens=3)
    assert [len(s) for s in steps] == [3, 3]
    off = run_from_config(build(False), out_dir=tmp_path / "off")
    assert "lm" not in off["final_loss"] and not (tmp_path / "off" / "model.pt").exists()


def test_prompt_layout_is_identical_alone_batched_and_decoded() -> None:
    torch.manual_seed(0)
    model = StepJEPAModel(StepJEPAConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, lm_head=True)).eval()
    short, long = torch.tensor([5, 6, 7, 8]), torch.tensor([9, 10, 11, 12, 13, 14, 15, 16, 17])
    batch = torch.zeros(2, 9, dtype=torch.long)
    batch[0, :4], batch[1] = short, long
    lengths = torch.tensor([4, 9])
    with torch.no_grad():
        alone = model.rollout(short.unsqueeze(0), torch.tensor([4]), max_steps=3)
        both = model.rollout(batch, lengths, max_steps=3)
    for key in ("latents", "halt_probs", "logits", "step_inputs"):
        assert torch.allclose(alone[key][0], both[key][0], atol=1e-5), key
    lm = lambda o: model.lm_logits(o["latents"])
    assert torch.allclose(lm(alone)[0], lm(both)[0], atol=1e-5)
    # Halting floor: the same weights with floor 2 read out exactly the last latent; the default (1) is unchanged.
    floor_tokens, floor_lengths = torch.randint(1, 64, (2, 6)), torch.tensor([4, 6])
    with torch.no_grad():
        outs = {floor: StepJEPAModel(StepJEPAConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, min_steps=floor))
                .eval().rollout(floor_tokens, floor_lengths, 2) for floor in (1, 2)}
        readout = StepJEPAModel(StepJEPAConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2)).eval().answer_head
    assert (outs[1]["expected_steps"] >= 1).all()
    assert torch.equal(outs[2]["expected_steps"], torch.tensor([2.0, 2.0]))
    assert not torch.allclose(outs[1]["logits"], readout(outs[1]["latents"][:, -1]))
    with torch.no_grad(), pytest.raises(ValueError, match="min_steps"):
        StepJEPAModel(StepJEPAConfig(vocab_size=64, d_model=32, min_steps=2)).rollout(floor_tokens, floor_lengths, 1)
    batched = model.decode_latent_steps_batch(batch, lengths, max_steps=3, max_tokens=4)
    assert batched[0] == model.decode_latent_steps(short, max_steps=3, max_tokens=4)
    assert batched[1] == model.decode_latent_steps(long, max_steps=3, max_tokens=4)
