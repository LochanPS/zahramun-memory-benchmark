# Results of the frozen confirmation (indoor photos)

Rules: [`PLAN6.md`](PLAN6.md), pushed before the run. Scores: [`summary_confirm.json`](../results/second_look/summary_confirm.json). Both small models are complete (160 places each). Gemma 4 26B finished later (80 places, 27 December) and has its own section at the end.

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
- That the method is better than a plain vote in a stronger model (see below).
- Four fixed answer options, and damage added by us.

## Gemma 4 26B (80 places, two first views)

| First view | `read` | `vote` | `equal` | `weighed` | `weighed` - `read` |
|---|---|---|---|---|---|
| Poor | .600 | .700 | .750 | .750 | **+.150 (.050 to .250)** |
| Good | .750 | .762 | .775 | .762 | +.013 (-.025 to .062) |

| Rule | Gemma |
|---|---|
| 1. Beats reading by at least .05 | yes, +.081 (.025 to .138) |
| 2. Lower end above -.05 after a good first view | yes, -.025 |
| 3. Beats a plain vote | **no**, +.025 (-.031 to .081) |
| 4. Beats the newest look | yes, +.225 (.109 to .341) |

- **On indoor photos the stronger model loses accuracy too** when it reads its own note after a poor first view. On satellite pictures it lost almost none ([`RESULTS.md`](RESULTS.md)), so "only small models are hurt" was too strong. Why the two differ is not known.
- **A simpler method does as well for Gemma:** by the plan's wording, because rule 3 failed. Taking the most named answer over looks made without the note is not shown to be worse.
- **The overall verdict is unchanged: not confirmed**, because rule 2 failed in InternVL.
- 14 Gemma replies had no answer and count as guesses. 13 of them were looks without a note, so they work against `weighed` rather than for it.
- Gemma's probabilities are the ones it states, not read from the model. One stronger model, 80 places, wide intervals.
