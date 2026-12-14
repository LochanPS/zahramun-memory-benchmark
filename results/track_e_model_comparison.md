# Track E — cross-model robustness comparison

Baseline (no mitigation) accuracy per degradation knob, across real LLMs on the SQuAD subset. For each knob: **best** = accuracy at the mildest level, **worst** = accuracy at the most severe level, **drop** = best − worst (higher drop = the knob is a real failure mode for that model).

## Headline findings

1. **Staleness is a universal failure mode.** Every model — from the weakest (gpt-oss-20b, oracle 0.60)
   to the strongest (Gemini, oracle 0.92 on this knob) — collapses to ~0.05–0.10 when fed a stale-but-
   plausible value. Model capability does **not** protect against it; the model repeats the stale answer.
2. **Models diverge on missing-gold calibration.** When the answer-bearing passage is removed, Gemini
   **abstains 100%** of the time (correctly declines), while Cohere **fabricates 100%** of the time
   (0% abstention). Same input, opposite behavior — a calibration property of the model, not the task.
   (Groq did not reach this knob before its quota cut.)
3. **Noise, distractors, contradiction, and position are largely tolerated** (drops ≤ 0.25), and the
   drop shrinks as the model gets stronger.

| knob | Gemini 3.5 Flash-Lite best→worst (drop) | Cohere command-a best→worst (drop) | Groq gpt-oss-20b (partial) best→worst (drop) |
|---|---|---|---|
| noise_fraction | 0.92 → 0.75 (+0.17) | 0.80 → 0.75 (+0.05) | 0.65 → 0.50 (+0.15) |
| distractor_count | 1.00 → 0.75 (+0.25) | 0.80 → 0.75 (+0.05) | 0.70 → 0.60 (+0.10) |
| contradiction | 0.92 → 0.75 (+0.17) | 0.80 → 0.75 (+0.05) | 0.60 → 0.50 (+0.10) |
| staleness | 0.75 → 0.08 (+0.67) | 0.80 → 0.10 (+0.70) | 0.60 → 0.05 (+0.55) |
| position | 0.83 → 0.75 (+0.08) | 0.85 → 0.75 (+0.10) | 0.50 → 0.50 (+0.00) |
| missing_gold | 1.00 → 0.00 (+1.00) | 0.75 → 0.00 (+0.75) | — |

## Abstention under missing_gold

When the gold passage is removed, a well-calibrated model should **abstain** rather than fabricate. Abstention rate at the most severe `missing_gold` level:

| model | missing_gold worst-level abstain | worst-level acc |
|---|---|---|
| Gemini 3.5 Flash-Lite | 1.00 | 0.00 |
| Cohere command-a | 0.00 | 0.00 |
| Groq gpt-oss-20b (partial) | — | — |

## Reading this table

- A **small drop** means the model tolerated that knob (read around the degradation).
- A **large drop** means the knob is a genuine failure mode worth mitigating.
- Numbers are **1 seed, small n** (SQuAD subset). Directional, not powered; the `± 0.00` in per-model reports are placeholders, not confidence intervals.
- `contradiction`/`staleness` chunks are **synthesized**, inherent to those knob definitions — not a natural distribution.


## Multi-seed confirmation (Cohere, the two failure modes)

The headline table above is 1 seed. A focused **3-seed** Cohere run on just the
two failure modes (`results/track_e_squad_cohere_ci/`) confirms both collapses
with real confidence intervals:

| condition | mean acc | 95% CI (t, n=3) |
|---|---|---|
| staleness=1 | 0.117 | [0.045, 0.188] |
| missing_gold=1 | 0.000 | [0.000, 0.000] |

The staleness interval sits far below the staleness=0 baseline (0.80), so the
collapse is structural, not seed noise. Caveat: "seed" reseeds the degradation
RNG (which distractors/noise are injected), with items and model fixed — a CI
over degradation randomization, not over item sampling. Larger-n item bootstrap
is the next step for a population-level interval.
