# Stage 4 results: when does reading your own note ruin the next look?

Rules were fixed first in [`PLAN4.md`](PLAN4.md). Fresh satellite sites: 160 for the two small models, 60 for Gemma 4 26B (Test B only). Brackets are 95% intervals over sites.

| Rule | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B | Outcome |
|---|---|---|---|---|
| 1. A bad first view does the damage (gap after a poor minus after a good first view, at least +.10) | +.23 (.14 to .32) | +.22 (.14 to .31) | not run | **Pass** |
| 2. It is about revisiting the same place (at least +.10) | +.02 (.01 to .04) | +.05 (.04 to .08) | not run | **Fail** |
| 3. A wrong note beats a correct reading of the picture (at least 50%) | 97% (94 to 99) | 77% (71 to 84) | 84% (76 to 92) | **Pass, all three** |
| 4. A warning also loses right notes (drop of at least .30) | 0 | .38 (.31 to .46) | .80 (.68 to .91) | Holds in Gemma and InternVL, **not in Qwen** |

## Accuracy after five looks (looks 2-5 identical)
| First view | Qwen: reads its note | Qwen: ignores it | InternVL: reads its note | InternVL: ignores it |
|---|---|---|---|---|
| Poor | .381 | **.600** | .362 | **.494** |
| Fair | .481 | **.606** | .450 | .506 |
| Good | .694 | .681 | **.681** | .594 |

In Qwen, accuracy after five looks equals accuracy after the first. Four more pictures added nothing.

## What it means
- **The first view decides.** This is a likely reason, not a tested one, why the published fix gains so little on ordinary video: first views there are usually fine.
- **Ignoring the note is not always right.** After a good first view it made InternVL worse: -.09 (-.16 to -.02).
- **The models copy words more than they trust a memory.** Told that the note was about a *different* site, they still repeated a wrong one in 97% (Qwen) and 82% (InternVL) of cases. As fixed in advance, the finding is reported that way.
- **A warning is no clean repair.** It barely moved Qwen. It cut wrong-note copying in InternVL (77% to 26%) and Gemma (84% to 13%), but right notes were lost too: where the picture alone was misread, a right note was used 62% and 18% of the time, down from 100% and 98%.

## What counts against it
- **The warning said "Trust what you see now".** A model that then drops its note may be obeying, not failing to weigh. Rule 4 passed as written but cannot show that models are unable to weigh. **Checked since:** without that sentence, and told how reliable its note is, Gemma does weigh it ([`RESULTS5.md`](RESULTS5.md)). So rule 4 should not be read as "models cannot weigh their notes".
- **There is some weighing.** Wrong notes were followed less on good pictures than on poor ones: by .25 (.19 to .32) in InternVL, .20 (.10 to .30) in Gemma, .03 (.01 to .06) in Qwen.
- Gemma was not run on five looks here. In stage 2 it lost little accuracy that way.
- One image type, four options, one-word notes that we wrote. 9 of Gemma's 60 no-note replies on poor pictures gave no answer; by the rule fixed in advance they count as misread. Leaving out unanswered cases gives the same picture.
