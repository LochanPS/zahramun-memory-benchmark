# Is it the view quality? Results

30 December 2026. Rules in [`PLAN2.md`](PLAN2.md), fixed before the run. 40 new worlds, 8 days each, all replies readable, scored once. Data: `results/self_sealing/plan2/`, `summary_plan2.json`.

| Medicine found per day | Gemini 3.5 Flash-Lite (decides) | Gemini 3.1 Flash-Lite (extra) |
|---|---|---|
| `verdict`: "no medicine here" | 1.72 | 1.63 |
| `tagged`: the same, plus "from an unclear view" | 1.88 | 1.89 |
| `log`: every look with its day, no view quality | **2.02** | **2.05** |
| Fixed rule `targeted`, same worlds | 2.11 | 2.11 |

| Rule | Gemini 3.5 (decides) | Gemini 3.1 |
|---|---|---|
| 1. `tagged` - `verdict` at least +.10, interval above 0 | +.15 (-.01 to .30): **fail**, just | +.27 (.14 to .41): pass |
| 2. `tagged` - `log`, interval above 0 | -.15 (-.28 to -.01): **fail** | -.16 (-.28 to -.04): fail |
| 3. `log` - `verdict` (reported only) | +.30 (.13 to .47) | +.43 (.29 to .58) |

## What it means
- **We do not claim that the view-quality label works for an agent that chooses where to look.** The deciding model missed the rule. The other model passed, so the label may help, but the plan said which model decides.
- **The list of looks did better than the label in both models.** Both intervals lie wholly below 0. We expected the opposite. The plain list gains about as much over the bare verdict as the full notes did in the [first test](RESULTS.md) (+.32 and +.40, on other worlds).
- A likely reason, not tested: a list shows how often and how recently a room was searched. The label shows only the clearest view so far.
- Not tested here: whether view quality adds anything to a list of looks. The full notes with both were run only on the first 40 worlds.

## What it changes in the main study
The label helps Gemma when it looks at the same place again ([`RESULTS8`](../second_look/RESULTS8.md)). That result stands, but it does not carry over by itself to choosing where to look. The practical advice is now: keep a line for every look; do not overwrite the note with a verdict.

**Limits.** Text-only simulated world with rates we chose, two models from one maker.
