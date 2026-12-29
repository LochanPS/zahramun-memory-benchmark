# The labelled note holds up on 240 new places

Rules: [`PLAN8.md`](PLAN8.md), fixed before any run and scored once, when all 240 places were complete (29 December 2026). Gemma 4 26B, new indoor photos, a poor first view, five looks. Numbers: [`summary_repeat.json`](../results/second_look/summary_repeat.json).

| Way of keeping notes | Accuracy after five looks |
|---|---|
| First look only | .403 |
| Plain note | .525 |
| Note + "made on an earlier visit" (says nothing about quality) | .554 |
| Note + "made from a very unclear view" | **.646** |
| No note read, looks weighed outside | **.679** |

| Rule | Result |
|---|---|
| 1. The label helps (+.05, interval above 0) | **pass**, +.121 (.071 to .175) |
| 2. Because of what it says: label beats the neutral sentence | **pass**, +.092 (.042 to .142) |
| 3. Not more than .05 worse than weighing outside | **fail**, -.033 (-.090 to .022) |

**Reading.** By the plan's wording, the claim stands for this model: storing how clear the view was with the note repairs much of the damage of a poor first view, and what the label says matters. Rule 3 fails: we cannot exclude that weighing the looks outside the model is better by more than .05.

**It no longer depends on empty replies.** On the 232 places where every reply had an answer, the gain is +.129 (.078 to .185). In the first test ([`RESULTS7.md`](RESULTS7.md)) this check failed. Pooled over both tests, +.110 (.066 to .155); this decides nothing.

**How it works.** When the note came from a poor view and disagreed with Gemma's own reading of the new picture, Gemma repeated it 87% of the time with a plain note, 84% with the neutral sentence and 56% with the label. Notes from good views were still followed (92% or more).

**Two things to correct in the earlier story**
- Weighing outside also helps Gemma clearly here: +.154 (.095 to .214) over the plain note (not one of the rules). So the outside method is not only for small models. The label is what works *only* in the larger one.
- The neutral sentence gave a small gain of its own, +.029 (.004 to .058). About a quarter of the label's gain may come from adding any sentence.

**Limits.** One larger model, one kind of picture, four options, and the view's quality is given, not measured.
