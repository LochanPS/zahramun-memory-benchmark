"""Track E — RAG-under-degraded-retrieval stress-test harness (v1).

Model- and pipeline-agnostic. The degradation knobs operate on the *retrieved
chunk set*, so the harness works even without a real retriever: it can corrupt a
gold+distractor pool directly. A real deployment swaps in its own retrieve() and
generate() (any API or local model) via the Generator protocol.

Honest framing (see docs/TRACK_E_rag_degradation.md): this is a measurement /
diagnostic tool, not a new architecture. The reference is an *oracle retriever*
(a reachable ceiling), never a true information-theoretic optimum.
"""
from .degrade import Chunk, KNOBS, build_context, gold_chunk
from .generators import SimulatedGenerator, Generator, ABSTAIN, HALLUCINATION
from .harness import run_sweep, run_baselines
from .metrics import normalize, aggregate

__all__ = [
    "Chunk", "KNOBS", "build_context", "gold_chunk",
    "SimulatedGenerator", "Generator", "ABSTAIN", "HALLUCINATION",
    "run_sweep", "run_baselines", "normalize", "aggregate",
]
