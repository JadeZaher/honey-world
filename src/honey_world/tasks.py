"""Multi-step mirrored-twin deductive & entity-binding chains with disjoint train/eval vocabularies."""
from __future__ import annotations

from dataclasses import dataclass
import random
import torch

# Strictly disjoint vocabularies between train and eval so positive cue_effect proves transfer.
TRAIN_ENTITIES = ["Clara", "Owen", "Nora", "Liam", "Maya", "Finn", "Zoe", "Theo", "Ruby", "Milo"]
EVAL_ENTITIES = ["Lily", "Tony", "Anna", "Jack", "Emma", "Luke", "Sara", "Paul", "Kate", "Mark"]

TRAIN_CHAINS = [
    ("feline", "mammal", "warm"), ("canine", "mammal", "warm"),
    ("reptile", "coldblood", "cold"), ("amphibian", "coldblood", "cold"),
    ("oak", "tree", "wood"), ("pine", "tree", "wood"),
    ("granite", "rock", "stone"), ("basalt", "rock", "stone"),
]
EVAL_CHAINS = [
    ("sparrow", "bird", "feathered"), ("eagle", "bird", "feathered"),
    ("salmon", "fish", "scaled"), ("trout", "fish", "scaled"),
    ("tulip", "flower", "petals"), ("daisy", "flower", "petals"),
    ("copper", "metal", "shiny"), ("iron", "metal", "shiny"),
]


@dataclass(frozen=True)
class MirroredTwin:
    """Two prompts A/B that swap one premise and flip the binary label (0 vs 1)."""

    pair_id: str
    hops: int
    prompt_a: str
    steps_a: list[str]
    label_a: int
    prompt_b: str
    steps_b: list[str]
    label_b: int


def encode_bytes(texts: list[str], max_len: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [t.encode("utf-8")[:max_len] for t in texts]
    lengths = torch.tensor([max(1, len(b)) for b in encoded], dtype=torch.long)
    width = int(lengths.max().item())
    tensor = torch.zeros(len(texts), width, dtype=torch.long)
    for i, b in enumerate(encoded):
        if b:
            tensor[i, : len(b)] = torch.tensor(list(b), dtype=torch.long)
    return tensor, lengths


def generate_twins(split: str, count: int, hops: int = 2, seed: int = 7) -> list[MirroredTwin]:
    """Generate `count` mirrored twin pairs requiring `hops` latent steps to bind entity -> class."""
    rng = random.Random(seed)
    entities = TRAIN_ENTITIES if split == "train" else EVAL_ENTITIES
    chains = TRAIN_CHAINS if split == "train" else EVAL_CHAINS
    pos_chains = [c for i, c in enumerate(chains) if (i // 2) % 2 == 0]
    neg_chains = [c for i, c in enumerate(chains) if (i // 2) % 2 == 1]

    twins: list[MirroredTwin] = []
    for idx in range(count):
        ent = rng.choice(entities)
        c_pos = rng.choice(pos_chains)
        c_neg = rng.choice(neg_chains)
        # Build a chain of `hops` intermediate logical rules; swapping the first fact flips the answer.
        rules_pos = [f"{ent} is a {c_pos[0]}."] + [f"Every {c_pos[0]} is {c_pos[1]}."]
        rules_neg = [f"{ent} is a {c_neg[0]}."] + [f"Every {c_neg[0]} is {c_neg[1]}."]
        steps_a = [f"{ent} -> {c_pos[0]}", f"{ent} -> {c_pos[1]}"]
        steps_b = [f"{ent} -> {c_neg[0]}", f"{ent} -> {c_neg[1]}"]
        if hops >= 3:
            rules_pos.append(f"Every {c_pos[1]} is {c_pos[2]}.")
            rules_neg.append(f"Every {c_neg[1]} is {c_neg[2]}.")
            steps_a.append(f"{ent} -> {c_pos[2]}")
            steps_b.append(f"{ent} -> {c_neg[2]}")
        # Distractor rule so the model cannot rely on the last-mentioned class blindly.
        distractor = f"Every {c_neg[0]} is {c_neg[1]}."
        distractor_b = f"Every {c_pos[0]} is {c_pos[1]}."
        prompt_a = " ".join(rules_pos + [distractor, f"Question: Is {ent} {c_pos[min(hops - 1, 2)]}?"])
        prompt_b = " ".join(rules_neg + [distractor_b, f"Question: Is {ent} {c_pos[min(hops - 1, 2)]}?"])
        twins.append(
            MirroredTwin(
                pair_id=f"{split}-h{hops}-{idx:04d}",
                hops=hops,
                prompt_a=prompt_a,
                steps_a=steps_a[:hops],
                label_a=1,
                prompt_b=prompt_b,
                steps_b=steps_b[:hops],
                label_b=0,
            )
        )
    return twins
