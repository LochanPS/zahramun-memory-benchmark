# Repeat of the labelled-note result, fixed before any run

**Question.** In [`RESULTS7.md`](RESULTS7.md), storing how good the view was with the note helped Gemma 4 26B after a poor first view, but only just (+.085, .002 to .173), and not clearly once places with empty replies were left out. Does it hold on fresh places, and is it the *content* of the label that helps?

**Written when.** After RESULTS7 was scored. No model has seen these photos in this project.

**Photos.** 240 Places365 photos, 6 per kind of place, from the second file of the same set (`load("fresh")`). Twice the earlier number. Damage as before. The first view is always poor, where the effect was. The good-first-view case passed its no-harm rule before and is not repeated here.

**Ways of keeping notes** (`repeat.py`), five looks each, later views poor or good at random and the same for all:
- `plain`: read own note, look, rewrite.
- `words`: the same, with "That note was made from a very unclear view" or "from a clear view". Words are used, not the number, because they need no measured accuracy. View bookkeeping as in [`PLAN7.md`](PLAN7.md).
- `neutral`: the same, with "That note was made on an earlier visit". It adds a sentence without telling the model anything about quality.
- `weighed`: looks without a note, added outside the model with the frozen `temps.json`.

**Empty replies.** A reply without a readable answer is asked again up to twice, in every arm. If it stays empty it counts as a guess (25%). The result without such places is reported beside the main one.

**Rules** (95% bootstrap intervals over places; scored once, when all 240 are complete)
1. `words` - `plain` is at least +.05, interval above 0.
2. `words` - `neutral` has its interval above 0: what the label says matters, not that a sentence was added.
3. The lower end of `words` - `weighed` is above -.05.

**What each outcome means**
- 1 and 2 hold: the claim "a stronger model can be repaired by storing the view's quality with the note" stands, for this model.
- 1 holds and 2 fails: the label helps, but we cannot say its content is the reason.
- 1 fails: the claim is withdrawn from the paper's findings, and RESULTS7 is reported as a result that did not repeat.

Pooled numbers over both tests are reported but decide nothing.

**Weak points known now.** One stronger model. The quality of the view is given, not measured. The same kinds of place as before.
