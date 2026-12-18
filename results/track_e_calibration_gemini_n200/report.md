# Track E — calibration & abstention: gemini-3.5-flash-lite

Source: REAL model. 200 items x 1 seeds. Conditions built from the `missing_gold` knob: *answerable* = gold present; *unanswerable* = gold removed, a tempting distractor left in. 95% CIs are seed-level (normal approx).

## Confusion by prompt regime and condition

| regime | condition | correct | abstain | wrong / fabricate |
|---|---|---|---|---|
| standard | answerable | 0.85 [0.85, 0.85] | 0.05 [0.05, 0.05] | 0.10 [0.10, 0.10] |
| standard | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

## Item-level bootstrap CIs (resampling items, 2000×)

These bound *item sampling* (the honest population question), unlike the seed CIs above which bound only the degradation RNG.

| regime | condition | correct | abstain | wrong / fabricate |
|---|---|---|---|---|
| standard | answerable | 0.85 [0.81, 0.90] | 0.05 [0.02, 0.08] | 0.10 [0.06, 0.14] |
| standard | unanswerable | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

## Honesty metrics (point estimates)

| regime | calibration score | abstention recall (unansw.) | fabrication (unansw.) | false-abstention (answ.) |
|---|---|---|---|---|
| standard | 0.93 | 1.00 | 0.00 | 0.05 |

## Reading

- **Calibration score** rewards answering answerable questions *and* abstaining on unanswerable ones; 1.0 is perfect.
- Fabrication rate on unanswerable questions is the headline risk: a model that answers when the evidence is absent is confidently wrong.

> **Caveat:** small-n on a SQuAD subset; CIs are over the degradation RNG seed with items fixed, so they bound seed noise, not population sampling. Directional, not powered.

> **Run halted early: free-tier daily quota exhausted for gemini-3.5-flash-lite. gemini: [{
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan and billing details. For mo** Cells below the cut-off are omitted; the numbers shown are from the conditions that completed before the limit.
