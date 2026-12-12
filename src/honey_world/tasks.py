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


def encode_symbols(texts: list[str], vocab_size: int = 4096, max_len: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic word/symbol hashing tokenizer (1 token per symbol, 0 reserved for pad)."""
    import hashlib

    encoded = []
    for t in texts:
        toks = t.replace(".", " .").replace("?", " ?").split()[:max_len]
        ids = [1 + (int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little") % (vocab_size - 1)) for w in toks]
        encoded.append(ids)
    lengths = torch.tensor([max(1, len(ids)) for ids in encoded], dtype=torch.long)
    width = int(lengths.max().item())
    tensor = torch.zeros(len(texts), width, dtype=torch.long)
    for i, ids in enumerate(encoded):
        if ids:
            tensor[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return tensor, lengths


def encode_texts(texts: list[str], tokenizer: str = "byte", vocab_size: int = 256, max_len: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    if tokenizer == "symbol":
        return encode_symbols(texts, vocab_size=vocab_size, max_len=max_len)
    return encode_bytes(texts, max_len=max_len)


def symbol_id(word: str, vocab_size: int) -> int:
    import hashlib

    return 1 + (int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "little") % (vocab_size - 1))


def decode_tokens(ids: list[int], tokenizer: str, table: dict[int, str] | None = None) -> str:
    """Render ids as text; symbol ids go through a id->word table built from known texts (collisions: first wins)."""
    if tokenizer == "symbol":
        return " ".join((table or {}).get(i, f"<{i}>") for i in ids if i != 0)
    return bytes(i for i in ids if 0 < i < 256).decode("utf-8", errors="replace")


def symbol_table(texts: list[str], vocab_size: int) -> dict[int, str]:
    table: dict[int, str] = {}
    for t in texts:
        for w in t.replace(".", " .").replace("?", " ?").split():
            table.setdefault(symbol_id(w, vocab_size), w)
    return table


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


def _symbol_pool(split: str) -> list[str]:
    """Strictly disjoint 3-letter pseudo-symbol pools for procedural variable binding."""
    consonants = "bcdfghjklmnpqrstvwxz"
    vowels = "aeiou"
    all_syms = [f"{c1}{v}{c2}" for c1 in consonants for v in vowels for c2 in consonants]
    # Even indices -> train (~1000 symbols), odd indices -> eval (~1000 symbols), zero overlap.
    if split == "all":
        return all_syms
    return all_syms[0::2] if split == "train" else all_syms[1::2]


def _combo_split(syms: list[str]) -> str:
    """Route a sampled (entity, chain_a, chain_b) tuple to train or eval by blake2b hash parity."""
    import hashlib

    return "train" if hashlib.blake2b("|".join(syms).encode("utf-8"), digest_size=1).digest()[0] % 2 == 0 else "eval"


def _sample_symbols(rng: random.Random, split: str, split_mode: str, needed: int) -> list[str]:
    """Draw one symbol tuple: from a split-private pool (disjoint) or the shared pool filtered by combination hash."""
    if split_mode == "disjoint":
        return rng.sample(_symbol_pool(split), needed)
    pool = _symbol_pool("all")
    while True:
        syms = rng.sample(pool, needed)
        if _combo_split(syms) == split:
            return syms


def generate_procedural_twins(
    split: str, count: int, hops: int = 2, seed: int = 7, split_mode: str = "shared"
) -> list[MirroredTwin]:
    """Procedural random-symbol multi-hop chains; `shared` holds out combinations, `disjoint` holds out symbols."""
    if split_mode not in ("shared", "disjoint"):
        raise ValueError(f"unknown split_mode {split_mode!r}")
    rng = random.Random(seed)
    twins: list[MirroredTwin] = []
    for idx in range(count):
        # Sample distinct entity + two disjoint hop chains of length `hops`
        needed = 1 + 2 * hops
        syms = _sample_symbols(rng, split, split_mode, needed)
        ent = syms[0]
        chain_a = syms[1 : 1 + hops]
        chain_b = syms[1 + hops :]

        rules_a = [f"{ent} is {chain_a[0]}."] + [f"{chain_a[k]} -> {chain_a[k+1]}." for k in range(hops - 1)]
        rules_b = [f"{ent} is {chain_b[0]}."] + [f"{chain_b[k]} -> {chain_b[k+1]}." for k in range(hops - 1)]
        # Include the opposite chain's rules as distractors so both target symbols appear in both prompts
        distract_a = [f"{chain_b[k]} -> {chain_b[k+1]}." for k in range(hops - 1)]
        distract_b = [f"{chain_a[k]} -> {chain_a[k+1]}." for k in range(hops - 1)]

        query = f"Q: {ent} -> {chain_a[-1]}?"
        body_a = rules_a + distract_a
        body_b = rules_b + distract_b
        rng.shuffle(body_a)
        rng.shuffle(body_b)

        steps_a = [f"{ent} -> {chain_a[k]}" for k in range(hops)]
        steps_b = [f"{ent} -> {chain_b[k]}" for k in range(hops)]
        twins.append(
            MirroredTwin(
                pair_id=f"proc-{split}-h{hops}-{idx:04d}",
                hops=hops,
                prompt_a=" ".join(body_a + [query]),
                steps_a=steps_a,
                label_a=1,
                prompt_b=" ".join(body_b + [query]),
                steps_b=steps_b,
                label_b=0,
            )
        )
    return twins
