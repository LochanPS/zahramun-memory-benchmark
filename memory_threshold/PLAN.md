# Plan of the pilot (written and committed before the main run)

26 December 2026. **Already done before this plan:** speed tests and tiny trials on development facts only (seeds 5, 900-902), to check the code,
to pick models that fit the machine, and to choose three prompt wordings that work about equally well. They showed that the
small model makes roughly 0-3% mistakes on clean copies and 5-25% on damaged ones. No long run at the real settings was looked at.

## Settings

- **Memory:** 60 invented facts (20 four-digit codes, 20 dates, 20 invented towns), one short sentence each, kept in R copies.
- **A step:** each copy is damaged with probability p; then repair. 20 steps. A fact is *right* if its true value is the most common value
  stated by its copies (ties count as a fraction; read by code). Main score: **survival** = share right, averaged over steps 1-20.
  When no copy states the true value any more the fact is counted as lost for good and its run stops.
- **Damage, crude:** half one wrong character (a wrong day for dates), half a random wrong value.
  **Damage, realistic:** half an out-of-date value (one fixed old value per fact, so stale copies agree), half a summary that lost the value (template sentences).
- **Models:** repairer Qwen2.5-0.5B-Instruct; second model Qwen3-0.6B (thinking off); check with a stronger repairer Qwen2.5-1.5B-Instruct. Temperature 0.7, top 20 tokens.
- **Ways to repair:** `none`; `vote` (code, no model); `one` (one repair written to all copies); `indep` (every copy gets its own repair of the same prompt);
  `varied` (as `indep`, each with its own copy order and one of three wordings); `mixed` (as `varied`, two of five repairs by the second model); `second` (as `indep`, second model only);
  `log`: (safe) an undamaged, dated log of 12 facts with older values, read once; (hurt) copies damaged at the same rate, never rewritten, read once by the model.
- **Grid:** `one` R = 1, 3, 5, 9 and p = 0.03, 0.1, 0.2, 0.35, 0.5. `indep` R = 3, 5; `varied`, `mixed` R = 5; p = 0.1, 0.2, 0.35. `second` R = 5, p = 0.2.
  Stronger model: `one`, R = 3, 9, p = 0.2, 0.5, 30 facts. All ways to repair meet the same accidents.
- **Single repairs:** 300 *other* facts (seed 222; test facts seed 111), one third clean, the rest after one step of damage, R outputs each.
- **Equal cost:** `one` with 9 copies and `indep` with 3 copies both read 9 notes per step. Tokens are recorded for everything.
- 95% intervals: bootstrap over facts. Analysis: `memory_threshold/analyze.py`, committed with this plan.

## Predictions from single repairs

*State version (main test):* the toy model, but the repair step draws from the measured single repairs of memories with the same number of right copies and
of agreeing wrong copies (nearest state if fewer than 8). `joint` keeps repairs of the same memory together, so identical mistakes stay identical. `independent` has the same error
rates but draws every copy's repair separately. *Simple version:* the toy exactly as in `docs/MEMORY_THRESHOLD.md`, with two measured numbers (error e, shared part c).

## Rules

| claim | passes if | fails if |
|---|---|---|
| **1. Threshold** (`one`, main model) | for at least one kind of damage, 9 copies beat 3 at some p (interval above 0) **and** at a higher p they do not (upper end below 0.05, while survival with 3 copies is still above 0.1). *Strong pass*: 9 copies are significantly worse there | more copies help at every p, or at none |
| **2a. Same mistakes** | in damaged memories where a plain vote is right, two `indep` repairs (R=5) state the same wrong value at least 2x as often as chance (lower end of interval above 1), for both kinds of damage. Chance = error rate for that state squared, wrong values picked evenly among those shown | ratio interval includes 1 |
| **2b. Prediction (the heart)** | `joint` has mean absolute error at most 0.10 over all main-model cells **and**, in the per-copy arms, a smaller error than `independent` (interval of the gain above 0) | error above 0.10 = no prediction. Error fine but no gain = survival is predictable but identical mistakes are not what matters |
| **2c. Simple toy** | the two-number toy also has error at most 0.10 | otherwise the toy as written is too simple |
| **3. Making repairs differ** | `varied` or `mixed` beats `indep` at R=5 (interval above 0, all damage pooled). For `mixed` to count as *difference* and not just a better model, it must also beat both models alone at p = 0.2 | otherwise |
| **4. Worth the cost** | some model repair beats `none` at equal copies, **and** is not beaten by `vote` by more than 0.05, **and** beats the safe log read once | reported separately for each part |

**What sinks the idea:** 2b fails (single repairs do not predict survival); or 2a fails (mistakes no more alike than chance, so voting is enough). If 4 fails against
`vote`, repair by a model has no value for facts that code can compare, and the question must move to notes where code cannot vote. If only the safe log wins, the idea holds only where a safe log is impossible.

Known risks: a 0.5B model may fail only because it is weak (the stronger model is the check); 60 facts give intervals of about +-0.1 per cell; the main score hides differences when everything is lost early.
The test runs are run once; no setting changes after looking at them. Anything added later will be labelled as added later.

## Change of size, made before any long run was started

The first 18 minutes gave only single-repair jobs, half as fast as in the trial, and two of four workers ran out of memory. To stay near two hours: 48 test facts instead of 60 (the first 48 of the
same list) and 150 instead of 300 single repairs for the stronger model. No outcome had been looked at, only job times. Rules unchanged.

## Second change of size, still before any outcome was looked at

After two hours the background time limit stopped the run and four unfinished jobs were lost (jobs were saved only when complete; now every step is saved). To limit the overrun:
`mixed` with crude damage is rerun at p = 0.2 only (realistic damage has all three p), and the stronger model runs p = 0.2 only. Pooled comparisons use the cells both sides have. Rules unchanged.
