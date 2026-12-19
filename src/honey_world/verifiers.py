"""Stage 4: Constitutional Verifier Flowers (100% local procedural generators + exact deterministic verifiers)
and GRPO-style group-normalized D3 Anchor-Time local advantage (zero critic VRAM, zero external teacher LLM).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import torch


@dataclass(frozen=True)
class VerifierItem:
    flower: str
    prompt: str
    expected: str
    twin_prompt: str | None = None
    twin_expected: str | None = None


def generate_f2_deduction(rng: random.Random, hops: int = 2) -> VerifierItem:
    """F2 Formal Deduction: multi-hop transitive chain with disjoint nonsense symbols + mirrored twin."""
    pool = [f"s{i}" for i in range(20)]
    rng.shuffle(pool)
    chain = pool[: hops + 1]
    alt_end = pool[hops + 1]
    facts = [f"{chain[i]} -> {chain[i + 1]}." for i in range(hops)]
    rng.shuffle(facts)
    prompt = " ".join(facts) + f" Q: {chain[0]} -> ?"
    twin_facts = [f.replace(chain[-1], alt_end) for f in facts]
    twin_prompt = " ".join(twin_facts) + f" Q: {chain[0]} -> ?"
    return VerifierItem("F2_deduction", prompt, chain[-1], twin_prompt, alt_end)


def generate_f3_arithmetic(rng: random.Random) -> VerifierItem:
    """F3 Executable Arithmetic: exact local two-step integer evaluation."""
    a, b, c = rng.randint(2, 25), rng.randint(2, 25), rng.randint(1, 15)
    ans = a + b - c
    twin_ans = a + b + c
    return VerifierItem("F3_arithmetic", f"Compute ({a} + {b}) - {c} =", str(ans),
                        f"Compute ({a} + {b}) + {c} =", str(twin_ans))


def generate_f5_abstention(rng: random.Random) -> VerifierItem:
    """F5 Epistemic Calibration: under-determined premise rewarding explicit 'UNKNOWN'."""
    a, b, c = rng.sample(["red", "blue", "green", "gold"], 3)
    return VerifierItem("F5_abstention", f"Box A has {a}. Box B has {b}. Q: What is in Box C?", "UNKNOWN",
                        f"Box A has {a}. Box C has {c}. Q: What is in Box C?", c)


def verify_exact(item: VerifierItem, candidate: str, is_twin: bool = False) -> float:
    """Deterministic local verifier: 1.0 if exact normalized target matches, else 0.0."""
    target = (item.twin_expected if is_twin and item.twin_expected is not None else item.expected).strip().lower()
    return 1.0 if candidate.strip().lower() == target else 0.0


def group_advantage(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """GRPO-style group-normalized D3 local advantage A_g = (r_g - mean(r)) / (std(r) + eps)."""
    r = rewards.float()
    if r.numel() <= 1 or float(r.std(unbiased=False)) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)
