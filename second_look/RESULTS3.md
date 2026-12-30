# Stage 3 results: free-text notes, question asked only at the end

Rules were fixed first in [`PLAN3.md`](PLAN3.md). 160 fresh satellite sites, five looks each, notes of up to 40 words. Gemma 4 26B was run on the first 80 of them and scored once, on 30 December 2026.

| Accuracy from notes alone | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B (80 sites) |
|---|---|---|---|
| `first`: only the first note | .338 | .300 | .363 |
| `running`: read the note, look, rewrite it (usual design) | .388 | .356 | .491 |
| `careful`: the same, told to correct a wrong note | .369 | .356 | .541 |
| `last`: only the newest separate note | .406 | .331 | .406 |
| `merged`: separate notes folded into one by text-only calls | .487 | .487 | .491 |
| **`separate`: five notes, each written without the others** | **.537** | **.487** | .513 |
| `images`: all five pictures | .631 | .575 | .597 |

| Rule | Qwen3-VL-2B | InternVL3-2B | Outcome (small models) | Gemma, reported separately |
|---|---|---|---|---|
| 1. `separate` - `running` | +.15 (.07 to .23) | +.13 (.05 to .21) | Pass | +.02 (-.10 to .14): not shown |
| 2. `separate` - `careful` | +.17 (.08 to .26) | +.13 (.06 to .21) | Pass | -.03 (-.15 to .09): not shown |
| 3. `separate` - `last` | +.13 (.06 to .21) | +.16 (.08 to .23) | Pass | +.11 (-.02 to .23): not shown |

## Gemma: the effect is not shown
The plan said the effect is called general only if Gemma also passes rule 1. It does not, so **with free-text notes the loss is reported for the two small models only.**
- Reading and rewriting did not measurably hurt Gemma. The interval is wide, so with 80 sites a loss of up to about 14 points, or a gain of up to 10, is still possible.
- Gemma really does rewrite: its note stayed word for word the same after 4% of new pictures, against 49% and 67% in the small models. This was counted after scoring and had no rule.
- It fits the satellite result with one-word notes, where Gemma also lost little (+.03, -.06 to .11). Its clear losses are on indoor photos, and free-text notes were not tested there.
- Seven of its 560 replies gave no usable answer and count as a guess (.25), as planned.

## What it means for the small models
- The loss is not caused by one-word notes or by knowing the question in advance. It appears with ordinary free text.
- **The rewritten note mostly stops changing.** After a new picture, it was word for word the same as before 49% (Qwen) and 67% (InternVL) of the time. Asking for care raised that to 65% and 74%.
- **Memory is worth having here,** which stage 2 could not show.
- **It is the reading that hurts, not the single note.** `merged` stores one note, like `running`, and beats it by +.10 (.01 to .19) and +.13 (.05 to .21). It costs four more calls. This comparison had no rule set in advance.

## What counts against it
- Keeping the pictures still scores highest (InternVL's interval reaches zero).
- `separate` stores five notes, `running` one.
- It holds for two small models and is not shown for the larger one.
- Writing notes separately is [already published](https://arxiv.org/abs/2612.26075), and so is the harm of [repeated rewriting](https://arxiv.org/abs/2605.12978).

## What is already known about trusting text over pictures (checked 26 December 2026)
- [Words or Vision, 2503.02199](https://arxiv.org/abs/2503.02199): models trust given text over the picture; instructions shift this only a little.
- [The Illusion of Grounding, 2611.23127](https://arxiv.org/abs/2611.23127): measures how four models weigh text and picture against an ideal observer; none matches it, and InternVL3 there leans to the picture.
- [Option-Redirecting Bias, 2609.32489](https://arxiv.org/abs/2609.32489): text that supports a wrong option does the most harm. It argues that *training* on such text could teach a model to distrust all text.

**So "models copy text" is not new.** Two things we have not found published: what this does when the text is the agent's **own note, reused look after look**, and that a **plain warning makes a model drop right notes as well as wrong ones**. The second is only a stage 2 observation until the fresh-site test in [`PLAN4.md`](PLAN4.md) is scored. The search was not exhaustive.
