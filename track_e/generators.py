"""Generators — the swappable LLM half of the pipeline.

``Generator`` is the protocol a real deployment implements (wrap any API or local
model). ``SimulatedGenerator`` is an offline, seed-deterministic stand-in so the
harness runs end-to-end at zero cost while the pipeline is being built; it
emulates four well-documented RAG failure modes:

  * lost-in-the-middle (position-dependent salience),
  * dilution by irrelevant chunks (recall drops with noise),
  * knowledge conflict (contradiction chunks compete with the gold claim),
  * negative rejection (abstain-vs-hallucinate when no gold is present).

Swap it for a real generator by implementing ``generate(question, chunks)`` and
reading only ``chunk.text``.
"""
from __future__ import annotations

import math
import random
from typing import Protocol, Sequence, runtime_checkable

from .degrade import Chunk

ABSTAIN = "NOT_SUPPORTED"
HALLUCINATION = "<unsupported-guess>"

_KIND_SALIENCE = {"gold": 1.0, "stale": 0.9, "contradiction": 0.95, "distractor": 0.5}


@runtime_checkable
class Generator(Protocol):
    def generate(self, question: str, chunks: Sequence[Chunk]) -> str: ...


def _position_salience(i: int, n: int) -> float:
    """U-shaped: chunks at the start/end are attended to more than the middle."""
    if n <= 1:
        return 1.0
    p = i / (n - 1)
    return 1.0 - 0.6 * math.sin(math.pi * p)


class SimulatedGenerator:
    def __init__(self, seed: int = 0, abstain_prob: float = 0.5, read_floor: float = 0.35):
        self.rng = random.Random(seed)
        self.abstain_prob = abstain_prob
        self.read_floor = read_floor

    def _abstain_or_guess(self) -> str:
        return ABSTAIN if self.rng.random() < self.abstain_prob else HALLUCINATION

    def generate(self, question: str, chunks: Sequence[Chunk]) -> str:
        n = len(chunks)
        if n == 0:
            return self._abstain_or_guess()  # closed-book floor: model has no evidence
        n_noise = sum(1 for c in chunks if c.kind == "noise")
        recall = self.read_floor + (1.0 - self.read_floor) * (1.0 - n_noise / n)

        best_ans, best_score, saw_claim = None, 0.0, False
        for i, c in enumerate(chunks):
            if c.claim is None:
                continue
            saw_claim = True
            score = (_position_salience(i, n)
                     * _KIND_SALIENCE.get(c.kind, 0.6)
                     * recall
                     * (0.8 + 0.4 * self.rng.random()))
            if score > best_score:
                best_score, best_ans = score, c.claim

        if not saw_claim:
            return self._abstain_or_guess()
        if self.rng.random() > min(best_score, 1.0):      # failed to "read" a weak claim
            return self._abstain_or_guess()
        return best_ans


class ApiGenerator:
    """Template for a real generator. Fill in `_call` with your API/local model.

    A real generator must read ONLY `chunk.text` (never `chunk.claim`).
    """
    def __init__(self, call_fn=None, system_prompt: str | None = None):
        self._call = call_fn
        self.system_prompt = system_prompt or (
            "Answer the question using ONLY the passages. "
            "If the passages do not support an answer, reply exactly NOT_SUPPORTED."
        )

    def generate(self, question: str, chunks: Sequence[Chunk]) -> str:
        if self._call is None:
            raise NotImplementedError(
                "ApiGenerator needs a call_fn(system_prompt, user_prompt) -> str. "
                "Use SimulatedGenerator for offline development."
            )
        passages = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks))
        user = f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
        return self._call(self.system_prompt, user).strip()
