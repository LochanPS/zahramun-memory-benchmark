# Stage 2 results: what is a second look worth after reading your own notes?

Rules were fixed first in [`PLAN.md`](PLAN.md). 160 satellite test sites, five unequal looks each, same pictures for every method. **Gemma 4 26B is being rerun after a scoring fault (see the correction in the plan), so it has no rows yet.**

| Accuracy after look 5 | Qwen3-VL-2B | InternVL3-2B |
|---|---|---|
| First look only | .312 | .262 |
| `plain`: read own note, then look (usual design) | .319 | .350 |
| `score`: note plus how sure it was | .312 | .394 |
| `warned`: told the note may be wrong | .406 | .412 |
| `last`: latest look only, no memory | .519 | .481 |
| `vote`: look without the note, majority | .469 | .425 |
| **`blind`: look without the note, add up evidence** | **.569** | **.512** |
| `all`: all five pictures at once | .700 | .588 |

| Rule | Qwen3-VL-2B | InternVL3-2B | Outcome |
|---|---|---|---|
| 1. `blind` - `plain` | +.25 (.18 to .33) | +.16 (.09 to .24) | Pass |
| 2. Wrong note beats a picture the model reads correctly | 99% of 157 | 88% of 146 | Pass |
| 3. `blind` - `score` | +.26 (.18 to .33) | +.12 (.04 to .19) | Pass |
| 4. `blind` - `warned` | +.16 (.10 to .23) | +.10 (.03 to .18) | Pass |

## What it means
With the usual design, four more looks were worth almost nothing to one model and about a third of their value to the other. The agent did worse than one with **no memory at all**.

## What counts against it
- **Keeping all the pictures beats the fix** in both models. The fix only matters when pictures cannot be kept.
- **The fix is not clearly better than using the latest look alone:** +.05 (-.02 to .12) and +.03 (-.03 to .09). The first look was always poor, which favours later looks.
- **Notes also help:** when the note was right and the picture was misread, the note rescued the answer in 100% and 94% of cases.
- Adding up independent evidence is a textbook method. Only the finding about notes could be new.
- Both models are small, the note is a bare category, and the question is known in advance.

## Stronger model, partial check
Qwen 3.8 27B: the free daily limit ended this at 19 of 30 sites. Of 8 pictures it read correctly, a wrong note flipped 6, and 0 once it was warned. Too small to conclude from, but it suggests **a warning may be enough for stronger models**.

## Closest published work (checked 26 December 2026, before stage 3 results)
- **[StreamDuo, 2612.26075](https://arxiv.org/abs/2612.26075) already publishes the fix:** write each caption without seeing earlier ones, so an early error cannot spread. With Qwen3-VL-8B on ordinary video it gained only **0.16 to 0.77 points**.
- **[Useful Memories Become Faulty, 2605.12978](https://arxiv.org/abs/2605.12978):** repeated rewriting of text memory can fall below using no memory; keep the raw episodes.
- **[When Memory Lies, 2608.04574](https://arxiv.org/abs/2608.04574):** stale spatial memory can be worse than none for image-reading agents.

**So "look first, remember second" is not our contribution.** What may still be open is **when it matters**: almost nothing on ordinary video, 16 to 25 points here. The settings differ in at least four ways: repeated visits to the *same* place, a bad first view, model size, and the task. Which one causes the gap is untested, and is the question to answer next.
