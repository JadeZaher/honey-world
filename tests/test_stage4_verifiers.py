"""Flow tests for Stage 4: Constitutional Verifier Flowers & GRPO/D3 group advantage."""
from __future__ import annotations

import random
import torch

from honey_world.verifiers import (
    generate_f2_deduction,
    generate_f3_arithmetic,
    generate_f5_abstention,
    group_advantage,
    verify_exact,
)


def test_verifier_flowers_and_mirrored_twins():
    """F2 deduction, F3 arithmetic, and F5 abstention verify exact answers and mirrored twins."""
    rng = random.Random(7)
    for item in (generate_f2_deduction(rng, hops=3), generate_f3_arithmetic(rng), generate_f5_abstention(rng)):
        assert verify_exact(item, item.expected, is_twin=False) == 1.0
        assert verify_exact(item, "wrong_answer", is_twin=False) == 0.0
        assert item.twin_expected is not None
        assert verify_exact(item, item.twin_expected, is_twin=True) == 1.0
        assert verify_exact(item, item.expected, is_twin=True) == 0.0  # twin must flip!


def test_group_advantage_normalizes_rewards_and_handles_ties():
    """GRPO/D3 advantage gives positive weight to verified wins, negative to failures, and 0 on all-ties."""
    adv = group_advantage(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert float(adv[0]) > 1.0
    assert float(adv[1]) < 0.0
    assert float(adv.mean().abs()) < 1e-5
    assert float(group_advantage(torch.tensor([1.0, 1.0, 1.0])).abs().sum()) == 0.0
