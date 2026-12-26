# Stage 2 results: what is a second look worth after reading your own notes?

Rules were fixed first in [`PLAN.md`](PLAN.md). Satellite test sites, five unequal looks each, same pictures for every method. Small models: 160 sites. Gemma: 80 sites, rerun after a scoring fault (see the correction in the plan).

| Accuracy after look 5 | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| First look only | .312 | .262 | .509 |
| `plain`: read own note, then look (usual design) | .319 | .350 | .600 |
| `score`: note plus how sure it was | .312 | .394 | not run |
| `warned`: told the note may be wrong | .406 | .412 | .537 |
| `last`: latest look only, no memory | .519 | .481 | .559 |
| `vote`: look without the note, majority | .469 | .425 | .613 |
| `blind`: look without the note, add up evidence | **.569** | **.512** | **.625** |
| `all`: all five pictures at once | .700 | .588 | .653 |

| Rule | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| 1. `blind` - `plain` | +.25 (.18 to .33) | +.16 (.09 to .24) | **+.03 (-.06 to .11), fails** |
| 2. Wrong note beats a picture the model reads correctly | 99% of 157 | 88% of 146 | 86% of 42 |
| 3. `blind` - `score` | +.26 (.18 to .33) | +.12 (.04 to .19) | not run |
| 4. `blind` - `warned` | +.16 (.10 to .23) | +.10 (.03 to .18) | **+.09 (-.01 to .19), not shown** |

All four rules pass by the "two models" wording. **But we also said the effect would be called general only if Gemma showed it, and Gemma does not.**

## What it means
- **The loss in accuracy is a small-model result.** With the usual design, four more looks were worth almost nothing to one small model and about a third of their value to the other. Gemma lost little.
- **The copying is in all three.** A wrong note beat a picture the model could read correctly 86 to 99% of the time.
- **Why Gemma loses little, probably:** it copies right notes just as faithfully (100% of 44), and its first look is right half the time, so the two cancel. This is an explanation, not yet a test.
- **A warning did not make Gemma weigh the note; it made it ignore the note.** Wrong notes then won 15% of the time, and right notes helped only 12% of the time (from 100%). Accuracy did not rise (.60 to .54). Seen after the fact, so [`PLAN4.md`](PLAN4.md) tests it on fresh sites.

## What counts against it
- **Keeping all the pictures beats the fix** in both small models (no clear difference in Gemma). The fix only matters when pictures cannot be kept.
- **The fix is not clearly better than using the latest look alone:** +.05 (-.02 to .12), +.03 (-.03 to .09) and +.07 (-.03 to .16). The first look was always poor, which favours later looks.
- **Notes also help:** when the note was right and the picture was misread, the note rescued the answer in 100%, 94% and 100% of cases.
- Adding up independent evidence is a textbook method. Only the finding about notes could be new.
- The note is a bare category, and the question is known in advance.

## Stronger model, partial check
Qwen 3.8 27B: the free daily limit ended this at 19 of 30 sites. Of 8 pictures it read correctly, a wrong note flipped 6, and 0 once it was warned. Too small to conclude from. It did not test whether the warned model also ignored right notes, which Gemma did.

## Closest published work (checked 26 December 2026, before stage 3 results)
- **[StreamDuo, 2612.26075](https://arxiv.org/abs/2612.26075) already publishes the fix:** write each caption without seeing earlier ones, so an early error cannot spread. With Qwen3-VL-8B on ordinary video it gained only **0.16 to 0.77 points**.
- **[Useful Memories Become Faulty, 2605.12978](https://arxiv.org/abs/2605.12978):** repeated rewriting of text memory can fall below using no memory; keep the raw episodes.
- **[When Memory Lies, 2608.04574](https://arxiv.org/abs/2608.04574):** stale spatial memory can be worse than none for image-reading agents.

**So "look first, remember second" is not our contribution.** What may still be open is **when it matters**: almost nothing on ordinary video, 16 to 25 points here. The settings differ in at least four ways: repeated visits to the *same* place, a bad first view, model size, and the task. Which one causes the gap is untested, and is the question to answer next.
