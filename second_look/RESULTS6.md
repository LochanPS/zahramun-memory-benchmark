# Results of the frozen confirmation (indoor photos)

Rules: [`PLAN6.md`](PLAN6.md), pushed before the run. Scores: [`summary_confirm.json`](../results/second_look/summary_confirm.json). Both small models are complete (160 places each). **Gemma is unfinished (65 of 80 places) and is not scored here.**

**In short.** Four of the five rules hold in both small models. Rule 2 (no harm after a good first view) holds in Qwen and misses in InternVL, landing exactly on the limit. By the definition fixed in advance, **the method is not confirmed**. The gain after a poor first view is large in both.

## Correct after five looks

| | Qwen | InternVL |
|---|---|---|
| `last`: newest look only | .594 | .588 |
| `read`: read own note, look, rewrite | .617 | .652 |
| `vote`: most named answer | .665 | .708 |
| `equal`: looks added up without weights | .706 | .752 |
| **`weighed`: blurry looks count less** | **.713** | **.762** |

`weighed` minus `read`, by first view:

| First view | Qwen | InternVL |
|---|---|---|
| Poor | +.21 (.14 to .28) | +.26 (.18 to .34) |
| Fair | +.08 (.02 to .14) | +.08 (.03 to .14) |
| Good | -.006 (-.044 to .031) | -.006 (**-.050** to .037) |

## Rules

| Rule | Qwen | InternVL |
|---|---|---|
| 1. Beats reading by at least .05 | yes, +.10 (.06 to .14) | yes, +.11 (.07 to .15) |
| 2. Lower end above -.05 after a good first view | yes, -.044 | **no**, -.050 |
| 3. Beats a plain vote | yes, +.05 (.02 to .08) | yes, +.05 (.02 to .09) |
| 4. Beats the newest look | yes, +.12 (.06 to .18) | yes, +.18 (.10 to .25) |
| 5. Stated reliability is ignored | yes, 99% at 25, 60 and 95 | yes, 89%, 88%, 88% |

**About rule 2.** The measured difference is one place in 160 in both models. The lower end for InternVL is exactly 8 places in 160, which is .05, and the rule asks for *above* -.05. So a loss of up to 5 points cannot be ruled out. The rule is not being relaxed and the test is not being repeated.

## What this shows
- After a poor first view, a small model that reads its own note stays near its first answer (.49 and .50), although its later looks hold enough information to reach .71 and .76. This now holds for satellite pictures and indoor photos.
- Neither small model reacts to being told how reliable its note is.
- After a good first view there is no visible gain or loss.

## What this does not show
- **Counting blurry looks less is not shown to help.** Equal weights do almost as well: .006 worse in Qwen (0 to .015), .010 worse in InternVL (-.006 to .027). The gain comes from looking without the note and adding up probabilities, both of which are [known ideas](../docs/RELATED_WORK.md).
- Nothing yet about larger models. Gemma's part is still to come, and in [`RESULTS5.md`](RESULTS5.md) this kind of arithmetic did not help it.
- Four fixed answer options, and damage added by us.
