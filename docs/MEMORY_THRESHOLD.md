# Proposed direction: is there a survival threshold for an AI agent's memory?

> **Outcome, 26 December 2026: this question is dropped in this form.** A [novelty check](MEMORY_THRESHOLD_NOVELTY.md) found that
> thresholds for self-written memory and limits on voting are already published. A [pilot](../memory_threshold/RESULTS.md) with a real
> language model saw no threshold up to 50% damage, and a plain vote in code beat every model repair.
>
> **The toy model below is weaker than it looks.** Its 0.36 limit is simple arithmetic (0.995^200 = 0.37), and with any steady rate of shared
> mistakes and no outside source, memory has a *lifetime*, not a safe zone.
>
> **What held up:** single repairs predicted how long a self-repaired memory lasts (average error 0.04 over 64 settings, limit 0.10).
> **Candidate next question, not yet tested:** *how long can an agent trust its own notes, and can a short test predict it?* The next
> test should use free-text notes, real repeated summarising and the raw log as the main rival. "Better models repeat their mistakes
> more" also came up in the pilot, but related findings are already published (for example arXiv 2609.32035).

26 December 2026. A proposal with a toy model. Nothing here has been shown on a real language model yet.

## The question

An agent's memory is damaged while it works: notes are summarised again and again, go stale, or pick up noise. The
agent can repair its own memory, but the repair is done by the same imperfect model.

> **Is there a critical rate of damage below which an agent that repairs its own memory can remember for as long as it
> likes, and above which repair cannot save it?**

This returns to the project's first question, "at what degradation level does memory stop helping?" It joins three fields: agent
memory, reinforcement learning under partial observation, and fault tolerance. Von Neumann showed that reliable
computing is possible with unreliable parts, and quantum computing has a threshold theorem of the same kind.

## What the toy model says

A fact is kept in several copies. Each step, every copy is damaged with some probability and then all are rewritten
by majority vote, with a 2% chance that a rewrite goes wrong. Chance the fact is still right after 200 steps, at 20% damage per step:

| copies | 1 | 3 | 5 | 9 | 15 |
|---|---|---|---|---|---|
| repair mistakes independent | 0.00 | 0.00 | 0.03 | 0.85 | **1.00** |
| a quarter of repair mistakes identical in every copy | 0.00 | 0.00 | 0.01 | 0.31 | **0.36** |

With independent mistakes, more copies protect the fact, until damage passes roughly 40-50%. When the model makes the *same* mistake in
every copy, more copies stop helping. One model writing every copy is exactly where identical mistakes are likely.

## The claim to test, and what would sink it

1. **There is a threshold** with a real language model doing the repair: below some damage rate more copies help, above it they do not.
2. **Identical mistakes set the limit**, and measuring them on single repairs predicts long-run survival.
3. **The solution:** make repairs fail differently (different wording, order, or model per copy), spend repair on the facts the next
   decisions need, and show it keeps an agent working for longer at the same cost.

It is dropped or reduced if someone has already shown it; if single-repair measurements do not predict survival; if repair
mistakes are not identical more often than chance (then ordinary voting is enough); or if simply keeping the raw log always wins at equal cost.

## Closest work found so far (read only as search summaries)

- arXiv 2605.12978: memories become faulty when language models keep rewriting them; raw episodes stay competitive.
- arXiv 2607.08032: a rate-distortion view of compaction; errors grow with repeated irreversible summaries.
- arXiv 2609.25052: error in a store an agent writes to itself, including "capture" by its own wrong conclusions. **The closest; read first.**
- arXiv 2608.10502 and 2611.21019: repairing faulty agent memory.

The earlier study of confidence under degradation is paused, not deleted. See [`REPORT.md`](REPORT.md).
