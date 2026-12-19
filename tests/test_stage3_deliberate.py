"""Flow tests for Stage 3: System-2 Entropy-Gated Latent Deliberation."""
from __future__ import annotations

import torch

from honey_world.tiles.deliberate import DeliberationConfig, DeliberationController


def test_deliberation_halts_early_on_confident_logits_and_ponders_on_uncertain_logits():
    """Controller halts at min_steps=1 when logits are confident (low entropy) and runs
    all max_steps=4 when logits are uniform/uncertain (high entropy)."""
    cfg = DeliberationConfig(d_model=16, max_steps=4, halt_entropy_bits=1.0)
    ctrl = DeliberationController(cfg)
    z0 = torch.zeros(2, 4, 16)
    wave_fn = lambda x: torch.ones_like(x) * 0.1

    confident_readout = lambda x: torch.tensor([10.0, -10.0, -10.0, -10.0]).expand(2, 4, 4)
    uncertain_readout = lambda x: torch.zeros(2, 4, 4)

    _, _, steps_easy = ctrl.rollout(z0, wave_fn, confident_readout, min_steps=1)
    _, _, steps_hard = ctrl.rollout(z0, wave_fn, uncertain_readout, min_steps=1)
    assert steps_easy == 1
    assert steps_hard == 4
