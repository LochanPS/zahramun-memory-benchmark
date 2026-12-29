# Own notes that carry how good the view was: helps Gemma, not the small models

Rules: [`PLAN7.md`](PLAN7.md), fixed before any run. 160 fresh indoor photos per model, five looks each. Numbers: [`summary_remember.json`](../results/second_look/summary_remember.json). Gemma decides this test; its section is at the end.

Accuracy after five looks:

| First view | Way of keeping notes | InternVL3-2B | Qwen3-VL-2B |
|---|---|---|---|
| Poor | plain note | .463 | .438 |
| Poor | note + "right N% of the time" | .444 | .438 |
| Poor | note + "very unclear view" | .456 | .431 |
| Poor | no note read, looks weighed outside | **.681** | **.675** |
| Good | plain note | .725 | .662 |
| Good | note + "right N% of the time" | .725 | .662 |
| Good | no note read, looks weighed outside | .700 | .694 |

| Rule | InternVL | Qwen |
|---|---|---|
| 1. The number repairs a poor first view (+.05) | fail, -.019 (-.050 to .006) | fail, .000 |
| 2. No harm after a good first view | pass | pass |
| 3. As good as weighing outside, poor first view | fail, -.237 | fail, -.237 |
| 4. Words do as well as numbers | pass, but neither helps | pass, but neither helps |

**Reading.** As expected in the plan, storing the view's quality does nothing for the small models. When their note disagreed with their own no-note reading of the same picture, they repeated the note 88 to 100% of the time, whatever quality it carried. Qwen's results with and without the number are the same.

**Weighing against the plain note** was not one of this test's rules, but these are new photos. After a poor first view the gain is +.219 (.125 to .312) for InternVL and +.237 (.150 to .319) for Qwen, close to the +.26 and +.21 in [`RESULTS6.md`](RESULTS6.md). After a good first view it is -.025 (-.075 to .025) and +.031 (-.013 to .075), so harmlessness is again not shown for InternVL. The simple equal sum gets most of the gain (.644 and .631 after a poor view).

## Gemma 4 26B (120 places): rules 1 and 2 pass, narrowly

| First view | plain note | note + number | note + words | looks added outside (`weighed`) |
|---|---|---|---|---|
| Poor | .544 | **.629** | **.633** | .627 |
| Good | .708 | .704 | .708 | .677 |

| Rule | Gemma |
|---|---|
| 1. The number repairs a poor first view (+.05, interval above 0) | **pass**, +.085 (**.002** to .173) |
| 2. No harm after a good first view | **pass**, -.004 (-.031 to .021) |
| 3. As good as weighing outside, poor first view | **fail by the interval**, +.002 (-.060 to .067) |
| 4. Words do as well as numbers, poor first view | **fail by the interval**, +.004 (-.060 to .067) |

By the plan's wording, a stronger model *can* be repaired by storing how good the view was. In rules 3 and 4 the averages are equal, but 120 places are too few to exclude a loss of 5 points.

**Why it works.** When its note came from a poor view and disagreed with its own no-note reading, Gemma repeated the plain note 79% of the time, the numbered one 44% and the worded one 42%. Notes from good views were still followed (96 to 100%). The small models did not make this distinction.

**The pass is fragile.**
- The interval clears zero by .002.
- 57 Gemma replies had no answer. Leaving out places with an empty reply in these chains (103 left), both tags give +.078 with an interval from -.010 to about .17, which includes zero. (Checked afterwards.)
- In its favour: the two tags were run separately and agree; averaged, +.087 (.011 to .164). (Also checked afterwards.)
- Weighing outside did not clearly beat the plain note for Gemma here: +.083 (-.008 to .173), against +.150 in [`RESULTS6.md`](RESULTS6.md).

**Update, 29 December:** repeated on 240 new places, where the result is clear ([`RESULTS8.md`](RESULTS8.md)).
