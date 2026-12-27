# Planted objects: failed, dropped

Scored 27 December 2026 with the rules in [`PLAN.md`](PLAN.md), fixed and pushed before the run. 480 pictures per model. Numbers: [`summary.json`](../results/planted/summary.json).

| Which "no" answers are wrong? (AUC, .5 = guessing) | InternVL3-2B | Qwen3-VL-2B |
|---|---|---|
| Planted objects missed | .438 (.378 to .499) | .459 (.394 to .526) |
| How bad the view is | .652 | .615 |
| The model's own sureness | **.859** (.814 to .900) | **.857** (.808 to .904) |
| Sureness + view | .866 | .863 |
| Sureness + view + planted | .861 | .862 |
| Gain from planting | -.005 (-.010 to .000) | -.001 (-.006 to .004) |

| Rule | InternVL | Qwen |
|---|---|---|
| 1. Planting adds at least .03 to sureness + view | fail | fail |
| 2. Planting alone beats guessing | fail | fail |
| 3. Planted found as often as real ones, within .10 | fail | fail |

**Decision:** rule 1 failed in both models, so the idea is dropped. This tested one crude way of pasting (visible rectangle, random place, 6 copies); a more realistic one might do better, but we do not plan to keep adjusting it.

**Looked at afterwards, not a planned test.** Pasted objects were found *more* often on most pictures where the "no" was wrong, the opposite of what the idea needs. One possible reason is that the real object is still in those pictures.

**Worth keeping, also not a planned test.** The model's own yes/no probability was a good warning, even within one damage level (AUC .76 to .97). The most doubtful quarter of "no" answers held 54 of 95 mistakes (InternVL) and 52 of 80 (Qwen). A note that says only "no" throws this away. Saving a confidence with a memory is already published ([2602.16493](https://arxiv.org/abs/2602.16493), [2605.05583](https://arxiv.org/abs/2605.05583)), so this is support for the fix, not a new idea.
