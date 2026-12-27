# Own notes that carry how good the view was: small models scored, Gemma still to come

Rules: [`PLAN7.md`](PLAN7.md), fixed before any run. 160 fresh indoor photos per model, five looks each. Numbers: [`summary_remember.json`](../results/second_look/summary_remember.json). **Gemma decides this test and has not run yet.**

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
