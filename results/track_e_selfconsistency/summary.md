# RAG self-consistency "fix" — it fails, and the way it fails is the point

> **Correction (Dec 2026).** Statements below that vision's ensemble disagreement "collapsed", or that every internal
> signal must fail, are wrong: disagreement rose with damage. See `docs/REPORT.md` §6. The measurements are unaffected.

Source: `notebooks/colab_rag_selfconsistency.py`, **Qwen2.5-3B-Instruct** run locally on
a Colab GPU (no API caps), n=200 SQuAD items, K=5 samples (T=0.7), standard prompt.

| condition | greedy acc / abstain / **fabricate** | self-consistency acc / abstain / fabricate | mean agreement | agreement *on fabrications* |
|---|---|---|---|---|
| answerable | 0.77 / 0.00 / 0.23 | 0.74 / 0.05 / 0.21 | 0.897 | 0.83 (n=46) |
| **unanswerable** | 0.00 / 0.00 / **1.00** | 0.00 / 0.00 / **1.00** | **1.00** | **1.00** (n=200) |

## What it shows

1. **Qwen2.5-3B-Instruct is a confident fabricator.** Under the standard prompt it
   answers **100%** of unanswerable questions and is wrong on all of them (gold removed,
   it takes the distractor) — never abstaining. (Model-specific, as expected: the
   earlier probe found qwen-3.8-27b and gpt-oss *hedge*; this smaller instruct model
   fabricates, like command-a.)

2. **Self-consistency cannot fix it — because the fabrications are perfectly
   consistent.** The K=5 re-samples agree at **1.00** on the unanswerable fabrications,
   so a disagreement-based abstention gate never triggers: fabrication stays 1.00. The
   signal that the fix relies on has collapsed exactly in the regime where it is needed.
   (That the mean agreement is only 0.90 on *answerable* questions confirms sampling is
   genuinely stochastic — the model is simply *more* consistent when it is confidently
   wrong from the distractor than when it is right.)

3. **Small over-caution cost on answerable** (acc 0.77 → 0.74; 5% abstained), the same
   double-edge seen with the abstain-prompt fix.

## Why this matters (the cross-modal unification)

This is the **RAG analog of the vision severe-regime result**. In vision, a deep
ensemble's *disagreement* (mutual information) collapsed under the most severe
corruption (members shared blind spots), so the ensemble fix was only partial. Here, a
language model's *self-consistency* (sample agreement) collapses on confident
fabrication, so the self-consistency fix fails outright. **The same limit recurs across
modalities: an uncertainty signal built on disagreement is itself subject to the
information loss — when the system is confidently wrong, it is consistently so, and
nothing internal to the samples warns you.**

The honest corollary: the fix must match the failure mode. For *this* RAG failure the
working lever was the **explicit abstain prompt** (earlier: command-a fabrication
1.00 → abstention 1.00 with a one-line instruction), **not** sampling-agreement. A
verifier that checks the answer against the passage (external evidence, not internal
agreement) is the natural next probe — because external grounding is not subject to the
model's own blind spot.
