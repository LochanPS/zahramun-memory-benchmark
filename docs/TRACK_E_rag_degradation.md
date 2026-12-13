# Track E — RAG under Degraded Retrieval

> Status: **design / proposal** (not started). Written 2026-12-13.
> This extends the project's methodology (degradation knob × memory mechanism ×
> reference baseline) from toy RL (Tracks A/B) to a current, hiring-relevant LLM
> problem. It supersedes the Computer-Vision and Robotics tracks as the next
> active direction (see "Why this over CV/robotics").

## One-line thesis
Retrieval-augmented generation (RAG) answers degrade when the retrieved evidence
is imperfect. We **characterise that degradation under controlled knobs, measured
against an oracle-retrieval ceiling, and test whether a cheap mitigation closes
the gap** — packaged as a model- and pipeline-agnostic stress-test harness.

## Honest framing (read first)
- This is a **measurement / diagnostic** contribution, not a new architecture and
  not a breakthrough. Its value is a reusable tool + a clean controlled result.
- The area is **active and crowded** (see Prior work). A naive "RAG degrades under
  noise?" study is already done and is **not** publishable. Our only genuine
  differentiators are (a) the **controlled knob-sweep** (a degradation *profile*,
  not a single leaderboard number) and (b) the **oracle-ceiling gap** framing.
- The "optimum" here is weaker than in Track B. In Track B we had an *exact*
  Bayes-optimal (Kalman). Here the reference is an **oracle retriever** (feed the
  gold chunk): a reachable *ceiling*, not an information-theoretic optimum. Report
  it as "gap to oracle retrieval = headroom", never as a true optimality bound.
- Realistic ceiling for the effort: **a useful open-source developer tool + a
  workshop-tier paper**. Not a conference breakthrough, not a company on its own.

## Why this over CV / robotics
- CV/robotics need a GPU cluster + a physics simulator + new estimator
  derivations: multi-day builds, and a 4 GB consumer GPU can't carry them.
- RAG robustness runs on **API calls (no GPU)**, is what nearly every AI-product
  team cares about *right now*, and reuses our existing methodology directly.
- Crowdedness cuts both ways: hard to be novel, but maximally relevant to hiring.

## What RAG + "degraded retrieval" means (precise)
RAG = a **pipeline around** an LLM, not part of it:
`retriever (embedding model + vector DB + search) → chunking/reranking → generator LLM`.
The generator is swappable; the retrieval pipeline is **hand-built per product**,
so there is no single "RAG system" — which is exactly why a harness that tests
*your* pipeline is more useful than any fixed benchmark.
"Degraded retrieval" = the chunks handed to the generator are imperfect at query
time. That is the independent variable we sweep.

## Degradation knobs (the independent variables)
Each knob is swept over a few levels; the gold (correct) chunk's presence/position
is controlled explicitly.
1. **Noise fraction** — proportion of retrieved chunks that are irrelevant.
2. **Distractor count** — number of *plausible-but-wrong* chunks (hard negatives).
3. **Contradiction** — a chunk that directly contradicts the gold fact
   (knowledge-conflict robustness).
4. **Staleness** — gold chunk replaced by an outdated version of the same fact.
5. **Position** — index of the gold chunk in the context (lost-in-the-middle).
6. **Missing-gold** — gold chunk absent entirely (tests *negative rejection*:
   does the model abstain or hallucinate?).

## Reference baselines (the "ceiling" and "floor")
- **Oracle retrieval (ceiling):** only the gold chunk(s), no noise. Best the
  generator can do given perfect retrieval. The headline metric is the **gap**
  from each degraded condition to this.
- **No-context (floor):** model answers closed-book. Shows how much retrieval
  helps at all, and whether noisy retrieval is ever *worse* than nothing.

## Metrics
- **Answer accuracy** (exact-match / F1 for extractive QA; an LLM-judge or
  entailment check for free-form — judge prompt fixed and reported).
- **Abstention/hallucination rate** under missing-gold (negative rejection).
- **Degradation profile:** accuracy vs each knob level → one curve per knob.
- **Oracle gap:** `oracle_accuracy − condition_accuracy` at each level.
- All with seeds / multiple question sets → report **confidence intervals**
  (carry Track B's CI discipline over).

## Mitigation to test (the "hireable" half)
Characterising failure is table stakes; **a measured fix is what reads as real
work.** Start with one or two cheap, pipeline-level mitigations (no fine-tuning):
- **Context verifier / filter:** a lightweight pass that scores each chunk's
  relevance to the question and drops low-scorers before generation.
- **Self-consistency / abstention prompt:** ask the model to cite which chunk
  supports its answer and to say "not supported" if none does.
Report **how much of the oracle gap each mitigation recovers**, per knob. A clean
"recovers N% of the gap under heavy distractors, and halves hallucination under
missing-gold" is the resume/paper kernel.

## Harness architecture (the deliverable)
Model- **and** pipeline-agnostic:
- Input: a QA dataset with known gold passages; a pluggable `retrieve(query)` and
  a pluggable `generate(prompt)` (any API or local model).
- The harness **injects degradation** into the retrieved set per the knobs above
  (so it works even without a real retriever — it can corrupt gold+distractor
  pools directly), runs the sweep, and emits:
  - a machine-readable results table (knob × level × metric, with CIs),
  - a one-page **robustness profile** (curves + named failure modes, e.g.
    "collapses at ≥2 contradictions; hallucinates 40% under missing-gold"),
  - optional before/after for each mitigation.
- Ships as a small pip-installable package + CLI + example notebook.

## Datasets (candidates, verify licences)
Natural Questions / HotpotQA (multi-hop) for gold-passage QA; optionally the RGB
benchmark for comparison to existing noise-robustness numbers. Keep v1 to ONE
dataset done well.

## Prior work to position against (verify exact claims before citing)
- "Lost in the Middle" — position sensitivity of long-context use.
- RGB benchmark — noise robustness, negative rejection, counterfactual robustness.
- Self-RAG; Corrective RAG (CRAG) — retrieval-aware generation / correction.
- Knowledge-conflict / counterfactual-context studies.
Our niche vs these: the **controlled multi-knob sweep + oracle-ceiling gap +
a measured pipeline-level mitigation**, delivered as an agnostic harness. Do a
proper lit check before writing — assume overlap and find the uncovered seam.

## Scope / "done and proud"
- **v1 (realistic solo):** harness + one dataset + all six knobs + oracle/floor
  baselines + one mitigation, with CIs and a reproducible report. Open-source.
- **Paper:** short workshop write-up of the methodology + findings, honest about
  prior art and about the oracle-ceiling (not true-optimum) caveat.
- **Not claimed:** SOTA, a standalone company, a breakthrough. It is a useful
  tool + a credible method + reproducible numbers — which is genuinely worth
  being proud of and is directly hireable.

## Compute / cost
API calls only (no GPU). Bounded by (#questions × #knob-levels × #seeds × #models).
Start small (one model, a few hundred questions) to prove the pipeline, then scale.

## Relationship to Tracks A/B
Track B proves the *method* on a clean system with an exact optimum. Track E
applies the same lens to a problem people care about today. Pitch them together:
"rigorous methodology, validated on controlled RL, then applied to RAG robustness."
