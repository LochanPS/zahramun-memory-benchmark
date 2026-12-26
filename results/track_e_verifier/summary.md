# RAG external-grounding verifier — the affirmative fix, and its honest limit

> **Correction (Dec 2026).** Statements below that vision's ensemble disagreement "collapsed", or that every internal
> signal must fail, are wrong: disagreement rose with damage. See `docs/REPORT.md` §6. The measurements are unaffected.

Source: `notebooks/colab_rag_verifier.py`. Generator **Qwen2.5-3B-Instruct** (local,
no API caps); verifier **DeBERTa-v3-base-mnli-fever-anli** (an *independent* NLI model —
external grounding, not self-judgement). n=200 SQuAD items, K=3 self-consistency samples,
entailment-abstain threshold 0.5. Three fixes layered on the **same** greedy prediction.

| condition | greedy wrong | self-consistency wrong | **verifier** wrong | verifier abstain | mean entail (on wrong) |
|---|---|---|---|---|---|
| answerable | 0.25 | 0.23 | 0.215 | 0.08 | 0.83 |
| **unanswerable** (ungrounded) | 1.00 | 1.00 | **0.315** | **0.685** | 0.40 |
| **stale / collusion** (grounded-wrong) | 0.925 | 0.865 | 0.70 | 0.245 | 0.73 |

Verifier-as-detector **AUROC (entailment vs. correctness) = 0.75**.

## What it shows

1. **External grounding is the fix that works where internal disagreement failed.** On
   unanswerable questions the model fabricates 100% of the time and — as the
   self-consistency run showed — does so *consistently*, so internal agreement cannot
   catch it (self-consistency wrong stays 1.00). The **independent NLI verifier abstains
   on 68.5%** of those fabrications, cutting fabrication **1.00 → 0.315**, because the
   fabricated answer is usually *not entailed* by the passages (mean entailment 0.40).
   This is the affirmative result the project was missing: a signal from **outside the
   model's blind spot** restores the coupling that temperature, ensembles, and
   self-consistency could not.

2. **…but external grounding fails under collusion — the honest limit.** When a
   *misleading passage states a plausible wrong answer* (the stale condition), the verifier
   is largely **fooled**: the wrong answer *is* entailed by that passage (mean entailment
   on wrong answers 0.73), so it abstains on only 24.5% and fabrication stays 0.70. This
   reproduces, in our harness, the limit reported by GRAB-RAG (arXiv 2608.22228): an NLI
   verifier "fails when parametric memory and the misleading passage agree on the same
   wrong answer." The fix is bounded by whether the *grounding itself* is trustworthy.

3. **Small over-caution cost** on answerable questions (acc 0.75 → 0.705; 8% false
   abstention) — the same double-edge seen with every abstention lever.

## The unifying principle (why this closes the arc)

Across the whole project, a reliability signal helps only if it lives **outside the
failure's blind spot**:
- a single **temperature** is inside it (one scalar, fit on clean data) — *provably*
  can't fix heteroscedastic information-loss miscalibration (docs/THEORY.md);
- **internal agreement** (ensemble disagreement in vision, self-consistency in RAG) shares
  the blind spot — when a system is confidently wrong it is *consistently* wrong, so the
  signal collapses exactly in the severe regime;
- **external grounding** (an independent verifier) escapes the blind spot and *works* — on
  ungrounded fabrication — **until the external evidence is itself corrupted** (collusion),
  at which point even it fails.

There is no free lunch: reliability under information loss requires an *independent,
uncorrupted* signal, and each candidate fails precisely when that independence is lost.
