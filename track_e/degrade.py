"""Degradation knobs — the independent variables of Track E.

A real RAG generator sees only ``Chunk.text``. ``Chunk.claim`` is read *only* by
the offline SimulatedGenerator to emulate LLM behaviour without API calls; a real
generator ignores it. Each knob is swept over a few levels while the others stay
at their defaults, producing one degradation curve per knob.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

KINDS = ("gold", "stale", "contradiction", "distractor", "noise")


@dataclass
class Chunk:
    text: str                      # what a real generator sees
    kind: str                      # one of KINDS (simulation bookkeeping)
    claim: Optional[str] = None    # answer this chunk asserts; SIMULATION-ONLY


# knob -> levels swept
KNOBS = {
    "noise_fraction":   [0.0, 0.25, 0.5, 0.75, 1.0],   # share of irrelevant chunks
    "distractor_count": [0, 1, 2, 4, 6],               # plausible-but-wrong chunks
    "contradiction":    [0, 1, 2],                     # chunks contradicting the gold fact
    "staleness":        [0, 1],                         # gold replaced by outdated version
    "position":         [0, 2, 4, 7],                  # index of the gold chunk
    "missing_gold":     [0, 1],                         # gold absent entirely
}

# noise_fraction level -> absolute count of injected noise chunks
_NOISE_COUNTS = {0.0: 0, 0.25: 2, 0.5: 4, 0.75: 6, 1.0: 9}


def gold_chunk(item: dict) -> Chunk:
    return Chunk(text=item["gold_chunk"], kind="gold", claim=item["gold_answer"])


def _stale_chunk(item: dict) -> Chunk:
    return Chunk(text=item["stale_chunk"], kind="stale", claim=item["stale_answer"])


def _contradiction_chunks(item: dict, n: int):
    return [Chunk(text=item["contradiction_chunk"], kind="contradiction",
                  claim=item["contradiction_answer"]) for _ in range(n)]


def _distractor_chunks(item: dict, n: int, rng: random.Random):
    pool = list(item.get("distractors", []))
    rng.shuffle(pool)
    out = []
    for i in range(n):
        text = pool[i % len(pool)] if pool else f"Related but off-target passage {i}."
        out.append(Chunk(text=text, kind="distractor",
                         claim=item.get("distractor_answer", "UNSUPPORTED_GUESS")))
    return out


def _noise_chunks(item: dict, n: int, rng: random.Random):
    pool = list(item.get("noise_pool", []))
    rng.shuffle(pool)
    out = []
    for i in range(n):
        text = pool[i % len(pool)] if pool else f"Unrelated passage {i}."
        out.append(Chunk(text=text, kind="noise", claim=None))
    return out


def build_context(item: dict, knob: str, level, rng: random.Random):
    """Return the degraded retrieved set (list[Chunk]) for one knob at one level.

    All knobs other than the one being swept are held at their defaults.
    """
    include_gold = True
    gold_pos = 0
    chunks = []

    if knob == "noise_fraction":
        chunks = _distractor_chunks(item, 1, rng) + _noise_chunks(item, _NOISE_COUNTS[level], rng)
    elif knob == "distractor_count":
        chunks = _distractor_chunks(item, int(level), rng)
    elif knob == "contradiction":
        chunks = _contradiction_chunks(item, int(level)) + _distractor_chunks(item, 1, rng)
    elif knob == "staleness":
        if int(level) == 1:
            include_gold = False
            chunks = [_stale_chunk(item)] + _distractor_chunks(item, 1, rng)
        else:
            chunks = _distractor_chunks(item, 1, rng)
    elif knob == "position":
        chunks = _distractor_chunks(item, 2, rng) + _noise_chunks(item, 3, rng)
        gold_pos = int(level)
    elif knob == "missing_gold":
        include_gold = int(level) == 0
        chunks = _distractor_chunks(item, 1, rng) + _noise_chunks(item, 2, rng)
    else:
        raise ValueError(f"unknown knob: {knob!r}")

    rng.shuffle(chunks)
    if include_gold:
        gold_pos = max(0, min(gold_pos, len(chunks)))
        chunks.insert(gold_pos, gold_chunk(item))
    return chunks
