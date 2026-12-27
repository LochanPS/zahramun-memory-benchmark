# Own notes that carry how good the view was, fixed before any run

**Question.** In [`RESULTS5.md`](RESULTS5.md), Gemma 4 26B weighed a note sensibly when it was told, truthfully, how often such notes are right. Those notes were written by the test. Does the same work with the model's *own* notes over five looks, where the only thing stored with the note is how good the view was?

**Written when.** After stage 5 and after Qwen's part of [`PLAN6.md`](PLAN6.md) was scored. No answers on these photos exist yet.

**Photos.** 160 other Places365 photos, 4 per kind of place, used in no earlier test (`load("next")`). Damage as before. First view poor or good; the four later views are poor or good at random, the same for every way of keeping notes.

**Ways of keeping notes** (`remember.py`)
- `plain`: read own note, look, rewrite.
- `number`: the same, and the note says "Notes like this one are right N% of the time". N comes from the quality of the view and is the model's accuracy on *satellite* pictures without a note, to the nearest 5 (poor / good: Qwen 40 / 70, InternVL 30 / 70, Gemma 40 / 75). It is not adjusted to these photos.
- `words`: the same, with "made from a very unclear view" or "made from a clear view".
- If the model repeats its note, the note keeps its best view so far. If it changes the answer, the note takes the new view.
- For comparison, looks without a note: `last`, `vote`, `equal`, and `weighed` with the frozen `temps.json`.

**Models.** Gemma on the first 120 places, if the free service allows; the two small models on all 160.

**Rules** (95% bootstrap intervals over places). Gemma decides; the small models are expected to fail rule 1, since they ignored a stated reliability.
1. After a poor first view, `number` - `plain` is at least +.05, interval above 0.
2. After a good first view, the lower end of `number` - `plain` is above -.05.
3. After a poor first view, the lower end of `number` - `weighed` is above -.05: the model weighs as well as arithmetic does.
4. After a poor first view, the lower end of `words` - `number` is above -.05: plain words are enough.

**What each outcome means**
- 1 and 2 hold in Gemma: a stronger model can be repaired by storing the view's quality with the note.
- 1 fails: storing quality does not help. Together with Gemma's small loss so far, the accuracy damage is then reported as a small-model problem, and no fix for stronger models is claimed.

**Weak points known now.** `plain` cost Gemma little accuracy in earlier tests, so there may be nothing to repair and rule 1 may fail for that reason. The number ignores that repeated agreement makes a note more reliable. The quality of the view is given, not measured. One stronger model only.
