# Track E — RAG under Degraded Retrieval (harness v1)

A model- and pipeline-agnostic stress-test for retrieval-augmented generation.
It sweeps controlled **degradation knobs** over the retrieved chunk set, measures
answer quality against an **oracle-retrieval ceiling**, and reports how much of
the gap a cheap, pipeline-level **mitigation** recovers.

See `docs/TRACK_E_rag_degradation.md` for the full design and honest framing.
This is a **measurement/diagnostic tool**, not a new architecture; the oracle is
a reachable ceiling, not an information-theoretic optimum.

## Quick start (offline, zero API cost)

```bash
PYTHONPATH=. python -m track_e.cli --demo --mitigations --seeds 8
```

Outputs `results/track_e/report.md` (robustness profile with CIs, named failure
modes, mitigation recovery) and `results/track_e/results.csv`
(knob × level × seed × metric).

The default generator is a **simulation** so the whole pipeline runs with no
model and no network. It reproduces four documented RAG failure modes:
lost-in-the-middle, dilution by noise, knowledge conflict, and
abstain-vs-hallucinate under missing evidence.

## Degradation knobs

| knob | sweeps | tests |
|---|---|---|
| `noise_fraction` | share of irrelevant chunks | dilution / recall |
| `distractor_count` | plausible-but-wrong chunks | hard-negative robustness |
| `contradiction` | chunks contradicting the gold fact | knowledge-conflict |
| `staleness` | gold replaced by an outdated version | temporal correctness |
| `position` | index of the gold chunk | lost-in-the-middle |
| `missing_gold` | gold absent entirely | negative rejection |

## Plugging in a real model

Implement a generator that reads **only** `chunk.text` and returns a string
(`NOT_SUPPORTED` to abstain):

```python
from track_e.generators import ApiGenerator
gen = ApiGenerator(call_fn=lambda system, user: my_llm(system, user))
```

Then call `track_e.harness.run_sweep(dataset, ...)` with your generator, or extend
the CLI. A real retriever is optional: the harness injects degradation into a
gold+distractor pool directly, so it can characterise any pipeline — or just the
generator's robustness — without a vector DB.

## Dataset format (`data/example_qa.jsonl`)

One JSON object per line:

```json
{"id": "...", "question": "...", "gold_answer": "...", "gold_chunk": "...",
 "stale_answer": "...", "stale_chunk": "...",
 "contradiction_answer": "...", "contradiction_chunk": "...",
 "distractor_answer": "...", "distractors": ["..."], "noise_pool": ["..."]}
```

## Running against a real model

`scripts/track_e_real.py` drives the sweep against a live LLM (Gemini via its
OpenAI-compatible endpoint; the key is injected by the environment proxy as a
Bearer token — never pasted). It caches responses, paces calls for free-tier
rate limits, and stops gracefully if a per-day quota is hit, writing a partial
report.

```bash
PYTHONPATH=. python scripts/track_e_real.py --model gemini-3.5-flash-lite --seeds 1 --items 3
```

A first real run (Gemini 3.5 Flash-Lite, 3 items) is saved under
`results/track_e_real/`: the model was robust to noise/distractors/contradiction/
position on easy factoids and **abstained** (rather than hallucinated) under
staleness and missing-gold — with honest caveats about sample size in that
report. See it before trusting the numbers.

## Status

v1 skeleton: all six knobs, oracle/floor baselines, two mitigations
(context filter, abstention prompt), CIs, CSV + markdown report, and a real-model
runner (demonstrated on Gemini). Next steps: a real retrieval dataset
(NaturalQuestions/HotpotQA), larger item/seed counts (needs paid-tier quota), and
a lit check against Lost-in-the-Middle / RGB / Self-RAG / CRAG before any write-up.
