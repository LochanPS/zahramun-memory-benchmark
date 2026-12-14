"""Mitigations — cheap, pipeline-level fixes (no fine-tuning).

Each mitigation is a config dict the harness understands:
  {"name": str, "filter": callable|None, "abstain_boost": bool}

`filter(chunks) -> chunks` runs before generation. `abstain_boost` raises the
generator's willingness to say NOT_SUPPORTED (an abstention prompt). The harness
reports how much of the oracle gap each mitigation recovers, per knob.
"""
from __future__ import annotations

from typing import Sequence

from .degrade import Chunk


def relevance_filter(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Simulated context verifier: drop clearly-irrelevant chunks before generation.

    Stand-in for a lightweight relevance scorer. Offline it removes `noise`
    chunks (the ones a real scorer would rank lowest). A real implementation
    scores each chunk against the question and drops the low-scorers.
    """
    return [c for c in chunks if c.kind != "noise"]


# Prebuilt configs -----------------------------------------------------------
NONE = {"name": "baseline", "filter": None, "abstain_boost": False}
CONTEXT_FILTER = {"name": "context_filter", "filter": relevance_filter, "abstain_boost": False}
ABSTAIN_PROMPT = {"name": "abstain_prompt", "filter": None, "abstain_boost": True}
FILTER_PLUS_ABSTAIN = {"name": "filter+abstain", "filter": relevance_filter, "abstain_boost": True}

ALL = [NONE, CONTEXT_FILTER, ABSTAIN_PROMPT, FILTER_PLUS_ABSTAIN]
