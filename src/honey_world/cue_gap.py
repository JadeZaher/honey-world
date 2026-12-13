"""Mirrored-twin cue-gap items and summary, in the hexweave `honey_cue_gap` probe format.

Re-implemented (not imported) from the sibling probe: items carry `bits_good`/`bits_bad` once scored, so
`summarize` also accepts item lists produced by the hexweave scorer. See findings/WORLD-TEXT-SPEC.md section 3.
"""
from __future__ import annotations

import collections
import random
import re
import statistics

TARGET_GAPS = (2, 6, 12, 20, 32, 48, 80, 128)
GIRLS_BOYS = [("Lily", "Tony"), ("Anna", "Jack"), ("Emma", "Luke"), ("Mia", "Ben"), ("Sara", "Paul"),
              ("Rose", "Adam"), ("Kate", "Mark"), ("Lucy", "John")]
ANIMALS = [("cat", "dog", " meowed.", " barked."), ("duck", "frog", " quacked.", " croaked."),
           ("bird", "fish", " flew away.", " swam away."), ("cow", "pig", " mooed.", " oinked."),
           ("lamb", "bear", " bleated.", " growled."), ("bee", "ant", " buzzed.", " crawled.")]
REFLEXIVE_CORES = ["hurt", "cut", "hit", "saw", "knew", "was proud of", "looked at", "laughed at", "walked home by"]
POSSESSIVE_CORES = [("picked up", "bag"), ("lost", "hat"), ("got", "bat"), ("put on", "coat"), ("found", "ball"),
                    ("took", "toy"), ("got", "cup"), ("held", "book"), ("dropped", "key")]
ANIMAL_CORES = ["too", "also", "just", "then", "later", "again", "soon", "once more"]
FILLER_PIECES = ["after a long walk in the park", "on a warm and sunny day", "with a big smile",
                 "while the wind blew softly", "in the green garden near the river", "before the sun went down",
                 "with a bag full of apples", "on the way to the little shop", "under the tall old tree",
                 "at the end of the rainy week", "in the small blue room", "after the loud bell rang",
                 "near the quiet pond", "on the first day of spring", "as the clouds moved above",
                 "with a red kite in the sky", "beside the old wooden gate", "after a cup of warm milk"]
OPENING_PIECE = "who lived near the old red barn"
GENDERED = set("she her hers herself he him his himself mother father mom mum dad mommy daddy grandma grandpa "
               "grandmother grandfather boy girl man woman men women lady gentleman king queen prince princess "
               "sister brother son daughter aunt uncle wife husband mr mrs miss".split())
NAMES = {name.lower() for pair in GIRLS_BOYS for name in pair}
ANIMAL_WORDS = {word for pair in ANIMALS for word in pair[:2]} | {"bird", "birds", "fish", "dog", "cat"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _filler(rng: random.Random, pieces: list[str]) -> str:
    """Comma-wrapped neutral clauses; the opening clause, if chosen, goes first."""
    if not pieces:
        return ""
    return ", " + ", ".join(sorted(pieces, key=lambda p: (p != OPENING_PIECE, rng.random()))) + ","


def _choose_context(rng: random.Random, cores: list, target: int, taken: set, salt: int):
    """The (core, filler) whose gap is nearest `target` among random compositions not already taken."""
    best = None
    for _ in range(400):
        core = rng.choice(cores)
        count = rng.randint(0, 6)
        filler = _filler(rng, rng.sample(FILLER_PIECES + [OPENING_PIECE], count) if count else [])
        gap = len(filler) + 1 + len(core[0] if isinstance(core, tuple) else core)
        key = (salt, core, filler)
        if key in taken:
            continue
        if best is None or abs(gap - target) < best[0]:
            best = (abs(gap - target), core, filler, key)
            if best[0] == 0:
                break
    taken.add(best[3])
    return best[1], best[2]


def _twin_items(construction: str, target: int, index: int, rng: random.Random, taken: set) -> list[dict]:
    """Two mirrored items (A, B): one context except the equal-length cue, continuations swapped."""
    stem = f"gap_{construction}_{target:03d}_{index:02d}"
    if construction == "pronoun":
        girl, boy = GIRLS_BOYS[(index // 2) % len(GIRLS_BOYS)]
        reflexive = index % 2 == 0
        core, filler = _choose_context(rng, REFLEXIVE_CORES if reflexive else POSSESSIVE_CORES, target, taken, index // 2)
        verb, noun = (core, None) if reflexive else core
        template = "{cue}" + filler + " " + verb
        endings = (" herself.", " himself.") if reflexive else (f" her {noun}.", f" his {noun}.")
        cues = (girl, boy)
    else:
        first, second, first_sound, second_sound = ANIMALS[index % len(ANIMALS)]
        core, filler = _choose_context(rng, ANIMAL_CORES, target, taken, index)
        template = "The {cue}" + filler + " " + core
        endings, cues = (first_sound, second_sound), (first, second)
    items = []
    for side, other in ((0, 1), (1, 0)):
        context = template.replace("{cue}", cues[side])
        items.append({"id": f"{stem}{'ab'[side]}", "family": f"gap_{construction}_{target:03d}", "register": "story",
                      "context": context, "good": endings[side], "bad": endings[other], "mirror": f"{stem}{'ab'[other]}",
                      "cue": cues[side], "gap_bytes": len(context) - context.index(cues[side]) - len(cues[side])})
    return items


def _validate(items: list[dict], construction: str, target: int) -> None:
    """Asserts twin alignment, swapped continuations, a single cue and a gender-free filler."""
    by_id = {item["id"]: item for item in items}
    for item in items:
        twin = by_id[item["mirror"]]
        assert (twin["good"], twin["bad"]) == (item["bad"], item["good"])
        assert item["context"].replace(item["cue"], "#") == twin["context"].replace(twin["cue"], "#")
        assert len(item["context"]) == len(twin["context"]) and _words(item["context"]).count(item["cue"].lower()) == 1
        after = set(_words(item["context"][item["context"].index(item["cue"]) + len(item["cue"]):]))
        assert not after & GENDERED and not after & NAMES, item["id"]
        if construction == "animal":
            assert not after & ANIMAL_WORDS, item["id"]
        assert abs(item["gap_bytes"] - target) <= max(9, 0.2 * target), item["id"]


def generate(gaps: tuple[int, ...] = TARGET_GAPS, pairs: int = 60) -> list[dict]:
    """All twin items for both constructions and every target gap; the first 20 pairs per cell match hexweave's."""
    items = []
    for construction in ("pronoun", "animal"):
        for target in gaps:
            rng, taken, batch = random.Random(f"{construction}-{target}"), set(), []
            for index in range(pairs):
                batch += _twin_items(construction, target, index, rng, taken)
            _validate(batch, construction, target)
            items += batch
    return items


def summarize(items: list[dict]) -> dict:
    """Per family: twin-pair effect (bits_bad - bits_good, mirrored mean), SE, blind preference, counts, gap."""
    scored = {item["id"]: item for item in items}
    rows = collections.defaultdict(list)
    for item in items:
        if item["id"] < item["mirror"] and item["mirror"] in scored:
            margins = [scored[key]["bits_bad"] - scored[key]["bits_good"] for key in (item["id"], item["mirror"])]
            rows[item["family"]].append((margins, item["gap_bytes"]))
    summary = {}
    for family, pairs in sorted(rows.items()):
        effects = [sum(m) / 2 for m, _ in pairs]
        error = statistics.stdev(effects) / len(effects) ** 0.5 if len(effects) > 1 else 0.0
        summary[family] = {"pairs": len(pairs), "effect": statistics.mean(effects), "effect_se": error,
                           "positive": sum(e > 0 for e in effects),
                           "both_right": sum(m[0] > 0 and m[1] > 0 for m, _ in pairs),
                           "blind": statistics.mean(abs(m[0] - m[1]) / 2 for m, _ in pairs),
                           "gap_mean": statistics.mean(g for _, g in pairs)}
    return summary


def format_table(summary: dict) -> str:
    """One row per construction and target gap."""
    lines = [f"{'family':18}{'gap':>6}{'effect bits':>18}{'pos':>8}{'both':>6}{'|blind|':>9}"]
    for family, r in summary.items():
        lines.append(f"{family:18}{r['gap_mean']:6.0f}{r['effect']:+9.3f}±{r['effect_se']:.3f}"
                     f"{r['positive']:4d}/{r['pairs']:<3d}{r['both_right']:5d}{r['blind']:9.3f}")
    return "\n".join(lines)
