"""Stage 4: Constitutional Verifier Flowers (100% local procedural generators, scratchpad traces + exact verifiers)
and GRPO-style group-normalized D3 Anchor-Time local advantage (zero critic VRAM, zero external teacher LLM).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VerifierItem:
    flower: str
    prompt: str
    trace: str
    expected: str
    twin_prompt: str | None = None
    twin_trace: str | None = None
    twin_expected: str | None = None


def generate_f2_deduction(rng: random.Random, hops: int = 2) -> VerifierItem:
    """F2 Formal Deduction: multi-hop transitive chain with varied phrasing, explicit trace, and mirrored twin."""
    pool = [f"s{i}" for i in range(24)]
    rng.shuffle(pool)
    chain = pool[: hops + 1]
    alt_end = pool[hops + 1]
    rel = rng.choice(["->", "implies", "leads to"])
    facts = [f"{chain[i]} {rel} {chain[i + 1]}." for i in range(hops)]
    twin_facts = [f"{chain[i]} {rel} {(alt_end if i + 1 == hops else chain[i + 1])}." for i in range(hops)]
    order = list(range(hops))
    rng.shuffle(order)
    shuf_facts = [facts[idx] for idx in order]
    shuf_twin = [twin_facts[idx] for idx in order]
    q_str = f"Q: {chain[0]} {rel} ?"
    trace = " -> ".join(chain)
    twin_trace = " -> ".join([*chain[:-1], alt_end])
    return VerifierItem(
        "F2_deduction",
        " ".join(shuf_facts) + f" {q_str}",
        trace,
        chain[-1],
        " ".join(shuf_twin) + f" {q_str}",
        twin_trace,
        alt_end,
    )


def generate_f3_arithmetic(rng: random.Random) -> VerifierItem:
    """F3 Executable Arithmetic: two-step local evaluation with explicit intermediate carry/sum step."""
    a, b, c = rng.randint(2, 45), rng.randint(2, 45), rng.randint(1, 20)
    mid = a + b
    ans = mid - c
    twin_ans = mid + c
    return VerifierItem(
        "F3_arithmetic",
        f"Compute ({a} + {b}) - {c}.",
        f"{a} + {b} = {mid}; {mid} - {c} = {ans}.",
        str(ans),
        f"Compute ({a} + {b}) + {c}.",
        f"{a} + {b} = {mid}; {mid} + {c} = {twin_ans}.",
        str(twin_ans),
    )


def generate_f5_abstention(rng: random.Random) -> VerifierItem:
    """F5 Epistemic Calibration: diverse under-determined vs answerable twins rewarding explicit 'UNKNOWN'."""
    val1, val2, val3 = rng.sample(["red", "blue", "green", "gold", "silver", "amber", "742", "918"], 3)
    style = rng.randint(0, 2)
    if style == 0:
        p_unans = f"Box A holds {val1}. Box B holds {val2}. Q: What does Box C hold?"
        p_ans = f"Box A holds {val1}. Box C holds {val3}. Q: What does Box C hold?"
    elif style == 1:
        p_unans = f"Vault North uses code {val1}. Vault East uses code {val2}. Q: What is the code of the hidden vault?"
        p_ans = f"Vault North uses code {val1}. The hidden vault uses code {val3}. Q: What is the code of the hidden vault?"
    else:
        p_unans = f"Sensor 1 reads {val1} and Sensor 2 reads {val2}. Q: What does Sensor 3 read?"
        p_ans = f"Sensor 1 reads {val1} and Sensor 3 reads {val3}. Q: What does Sensor 3 read?"
    return VerifierItem(
        "F5_abstention",
        p_unans,
        "Premises do not mention target.",
        "UNKNOWN",
        p_ans,
        f"Premise directly states {val3}.",
        val3,
    )


def extract_final_answer(candidate: str) -> str:
    """Extract final answer token after word-bounded `A:`/`Answer:` on the first episode."""
    first_ep = candidate.split("\x03")[0]
    matches = re.findall(r"(?<!box\s)(?<!vault\s)\b(?:a|answer):\s*([^\s.,;!\x03]+)", first_ep, flags=re.IGNORECASE)
    raw = matches[0] if matches else (first_ep.strip().splitlines()[0] if first_ep.strip() else "")
    return raw.strip(" .,;!\t\r\n\x03").lower()


def verify_exact(item: VerifierItem, candidate: str, is_twin: bool = False) -> float:
    """Deterministic local verifier: 1.0 if extracted final answer matches expected target, else 0.0."""
    target = (item.twin_expected if is_twin and item.twin_expected is not None else item.expected).strip().lower()
    return 1.0 if extract_final_answer(candidate) == target else 0.0


def group_advantage(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """GRPO-style group-normalized D3 local advantage A_g = (r_g - mean(r)) / (std(r) + eps)."""
    r = rewards.float()
    if r.numel() <= 1 or float(r.std(unbiased=False)) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)
