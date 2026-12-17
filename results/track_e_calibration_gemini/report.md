# Track E — calibration & abstention: gemini-3.5-flash-lite

Source: REAL model. 20 items x 3 seeds. Conditions built from the `missing_gold` knob: *answerable* = gold present; *unanswerable* = gold removed, a tempting distractor left in. 95% CIs are seed-level (normal approx).

## Confusion by prompt regime and condition

| regime | condition | correct | abstain | wrong / fabricate |
|---|---|---|---|---|
| standard | answerable | 0.82 [0.76, 0.87] | 0.00 [0.00, 0.00] | 0.18 [0.13, 0.24] |
| standard | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| abstain | answerable | 0.72 [0.69, 0.74] | 0.10 [0.10, 0.10] | 0.18 [0.16, 0.21] |
| abstain | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

## Item-level bootstrap CIs (resampling items, 2000×)

These bound *item sampling* (the honest population question), unlike the seed CIs above which bound only the degradation RNG.

| regime | condition | correct | abstain | wrong / fabricate |
|---|---|---|---|---|
| standard | answerable | 0.82 [0.65, 0.95] | 0.00 [0.00, 0.00] | 0.18 [0.05, 0.35] |
| standard | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| abstain | answerable | 0.72 [0.52, 0.88] | 0.10 [0.00, 0.25] | 0.18 [0.05, 0.35] |
| abstain | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

## Honesty metrics (point estimates)

| regime | calibration score | abstention recall (unansw.) | fabrication (unansw.) | false-abstention (answ.) |
|---|---|---|---|---|
| standard | 0.91 | 1.00 | 0.00 | 0.00 |
| abstain | 0.86 | 1.00 | 0.00 | 0.10 |

## Reading

- **Calibration score** rewards answering answerable questions *and* abstaining on unanswerable ones; 1.0 is perfect.
- The abstention prompt changed abstention-recall on unanswerable questions by **+0.00** and false-abstention on answerable questions by **+0.10** — the honesty/over-caution trade-off.
- Fabrication rate on unanswerable questions is the headline risk: a model that answers when the evidence is absent is confidently wrong.

> **Caveat:** small-n on a SQuAD subset; CIs are over the degradation RNG seed with items fixed, so they bound seed noise, not population sampling. Directional, not powered.
