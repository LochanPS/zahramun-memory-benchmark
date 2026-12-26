# Stage 5 plan, fixed before any run: can the weighing be done outside the model?

**Why.** In stage 4 Gemma, once warned, dropped right notes along with wrong ones. That warning ended "Trust what you see now", so dropping the note may be plain obedience. It cannot show that a model is unable to weigh. (Seen before writing this: all stage 4 scores for Qwen and Gemma. InternVL was still running.) Here the model is told how reliable its notes are and nothing about which source to prefer.

**Already published.** [2610.32055](https://arxiv.org/abs/2610.32055) varies the stated accuracy of a text hint and compares models with Bayes' rule. [2610.19407](https://arxiv.org/abs/2610.19407) and [2611.23127](https://arxiv.org/abs/2611.23127) compare text and picture weighting with an ideal reader. Combining probabilities by Bayes' rule is textbook. What is tested here is narrower: an agent's own note about a place it sees again, and whether *look without the note, then combine by arithmetic* beats *read the note while looking*.

**Sites.** 160 RESISC45 test sites not used in stages 2-4. One look, poor and good. One given note, right or wrong (a random other option).

**Note text.** `Your memory of the site: "The aerial image shows a X." Notes like this one are right P% of the time.` with P = 25, 60, 95. With four options, 25% means the note says nothing.

**Ways to answer**
- `read`: the model sees picture, note and P.
- `outside`: the model sees only the picture. Its option probabilities are multiplied by P for the noted option and (1-P)/3 for each other one. Models are often too sure of what they see, so the picture probabilities are first softened by one temperature per model, fitted by log loss on that model's no-note answers to poor and good pictures from the stage 4 sites (none reused here). The score without this step is reported too.
- `switch`: the simple rival. Take the note if P is over 50, else the picture's answer.
- `picture`: ignore the note.

**Score.** Expected accuracy when notes really are right P% of the time: P x accuracy with the right note + (1-P) x accuracy with the wrong one. Averaged over the three P and both picture qualities.

**Models.** Qwen3-VL-2B and InternVL3-2B on 160 sites; Gemma 4 26B on the first 60. Gemma gives an answer and a stated probability; the rest is split evenly over the other options (no answer: 25% each; stated probabilities are kept between 25% and 99%).

**Rules** (95% bootstrap intervals over sites)
1. **Worthless notes are still followed:** at P = 25, where the picture alone gives another answer, the note is the answer at least 50% of the time, interval above 50%.
2. **Weighing outside beats reading:** `outside` - `read` at least +.05, interval above 0.
3. **It is weighing, not just switching:** `outside` - `switch` above 0, interval above 0. If this fails, the advice is only "do not show the note" and it is reported that way.

Each rule is called general only if all three models pass; otherwise the models that pass are named.

**Reported without a rule:** how often the note is followed at each P, on poor and good pictures.

**Limits known now.** P is given and correct; a real agent would have to estimate it. The notes are written by us, not by the model.
