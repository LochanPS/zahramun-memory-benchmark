# Stage 5 results: can the weighing be done outside the model?

Rules were fixed first in [`PLAN5.md`](PLAN5.md). One look at a fresh satellite site, with one note and a true statement of how often such notes are right. 160 sites for the small models, 60 for Gemma. Brackets are 95% intervals over sites.

**Short answer.** The small models ignore the stated reliability, and weighing outside them helps. Gemma uses it sensibly, and there is nothing left to gain from outside.

## How often the note is followed when the picture alone gives another answer
| Told that such notes are right | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| 25% (no information) | 99% | 91% | 44% |
| 60% | 99% | 92% | 81% |
| 95% | 99% | 92% | 92% |

Gemma also follows a note less when the picture is good: at 25%, 15% on good pictures against 67% on poor ones.

## Accuracy if notes really are right that often (average over the three levels)
| | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| `picture`: ignore the note | .522 | .416 | .469 |
| `read`: the model sees note and reliability | .604 | .633 | **.700** |
| `switch`: use the note only if usually right | .691 | .655 | .673 |
| `outside`: weigh by arithmetic | **.719** | **.671** | .686 |
| `outside` without the confidence correction | .679 | .619 | .667 |

| Rule | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| 1. Worthless notes still followed (over 50%) | Pass | Pass | **Fail** (44%, 37 to 52) |
| 2. `outside` - `read` at least +.05 | Pass, +.115 (.09 to .14) | **Fail**, +.038 (.02 to .06) | **Fail**, -.014 (-.05 to .02) |
| 3. `outside` - `switch` above 0 | Pass, +.028 (.02 to .04) | Pass, +.016 (.01 to .03) | **Fail**, +.013 (-.01 to .03) |

No rule holds in all three models, so none is claimed as general.

## What it means
- **It corrects stage 4.** There Gemma dropped right notes after a warning that ended "Trust what you see now". Given a number instead, it weighs. The stage 4 pattern is best read as obeying that sentence.
- **Copying one's own note is not one fixed weakness.** Without a reliability Gemma repeats a wrong note 84% of the time over a correct reading (stage 4). With one, it adjusts. The two small models do not.
- **Practical reading:** store with each note how good the view was. A capable model may then need nothing more; a small one needs the arithmetic done for it. The first half has only been tested here with numbers that were given and true.

## What counts against it
- The gain over the simple `switch` is small, and without the confidence correction `outside` loses to it in all three.
- Three models differ in size, maker and way of answering (Gemma may think first), so "small against large" is a guess at the cause.
- 60 sites for Gemma. Without a note it gave no answer to 12 of 60 poor pictures and 1 of 60 good ones; these get quarter credit.
- Models weighing text hints by stated accuracy has been [studied before](https://arxiv.org/abs/2610.32055). New here is only the agent's-own-note setting.
