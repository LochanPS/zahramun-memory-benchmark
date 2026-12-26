# Stage 2 plan, fixed before the test run: what is a second look worth once the agent has read its own notes?

**Idea.** Looking again should fix a bad first impression. But an agent usually reads its own note before it looks. If the note steers what it sees, later looks repeat the first mistake, like a second doctor who has already read the first doctor's opinion.

**Setup.** 160 RESISC45 test sites (40 scene types, 4 each, none used in stage 1's 120 images unless drawn by chance), four look-alike options, 5 looks per site.
Each look is a different random crop, turn and mirror with its own damage. The first look is always poor. Looks 2-5 are poor, fair or good at random. Quality levels were set on training images (one model right 42%, 54%, 92%).

**Ways of using the looks** (same pictures for all; after each look the note becomes the model's new answer)
- `plain`: reads its note ("The aerial image shows a X."), then looks. **The usual design.**
- `score`: the same, with how sure it was.
- `warned`: the same, told the note came from a poor view, may be wrong, and to trust what it sees.
- `blind`: looks without reading the note; code adds up the log-probabilities of all looks. **The proposed fix: look first, remember second.** Same number of model calls as `plain`.
- `vote`: looks without the note; code takes the most common answer (ties: higher total probability).
- `last`: only the latest look, no memory.
- `all`: all five pictures at once ("just keep the images").

**Models.** Qwen3-VL-2B, InternVL3-2B (another family), and Gemini 3.5 Flash-Lite when its free daily limit allows (stated confidence; as many sites as fit).

**Main measure.** Accuracy after look 5. 95% bootstrap intervals over sites, paired.

**Rules** (each must hold in at least 2 models; with only two models, in both)
1. **Notes waste looks:** `blind` minus `plain` at least +0.05, interval above 0. **If not, stop this line.**
2. **Notes override the eyes:** over looks 2-5 where the note is wrong and the same picture without a note is answered correctly, `plain` gives a wrong answer at least 20% of the time.
3. **A stored score is not enough:** `blind` minus `score` at least +0.03, interval above 0.
4. **A warning is not enough:** `blind` minus `warned` at least +0.03, interval above 0.

**Fairness check.** Notes can also help. Where the note is right and the picture alone is answered wrongly, report how often `plain` is right.
**Also reported.** Share of the gain from looking again that `plain` keeps: (its accuracy after look 5 minus after look 1) / (the same for `blind`). `all` and `last` against `blind`.

**Addition, logged after the first model (Qwen3-VL-2B) was scored and before any test run of this one.** Small models may simply copy text, so a stronger model is needed. Gemini's daily limit is spent, so the third model is
**Gemma 4 26B** (free API, reasons before answering), on the same sites in the same order, 80 sites or as many as the service allows in whole blocks of 8.
It gives no letter probabilities, so it states an answer and a probability; `blind` then adds logs of the stated probability for its answer, with the rest split evenly over the other three.
`score` is left out to save calls. Rules 1, 2 and 4 now need 2 of 3 models, **and I will call the effect general only if Gemma also shows it.** Rule 3 needs both small models.

**Second addition, logged before running.** Gemma's free service is overloaded; its run keeps retrying. Because free calls to other strong models are scarce (100 a day), a small direct check of rule 2 is added on **Qwen 3.8 27B** (Groq):
30 sites, one *good* look each, asked three ways: no note, `plain` with a wrong note, `warned` with a wrong note. The wrong note is Qwen3-VL-2B's answer to a poor look at that site where that was wrong, so it is a mistake a model really made, though not this model's own.
Measure: of pictures answered correctly without a note, the share answered wrongly with it. Same bar: 20%. It cannot show rule 1.

## Correction to the Gemma run, written before rerunning it (26 December 2026)
The first Gemma run (80 sites) is **not used**. In 112 replies the model spent its whole length limit thinking and gave no answer: 62 of 400 looks without the note, 34 of 320 warned, 15 of 80 with all pictures, but only 1 of 320 with the plain note. The code scored these as the first option and also wrote that option down as a note. This was found after seeing that run's scores (`blind` - `plain` +.06, -.04 to .16).

Fixed the same way for every method:
- If thinking uses up the limit, the same question is asked again with thinking off.
- If there is still no answer ("None", unreadable picture), the look scores .25, a blind guess, adds no evidence and writes no note. The earlier note stands.
- A stated chance below .26 is raised to .26, because the chosen option of four cannot be the least likely.

Same sites, pictures, prompts and rules; saved replies are reused. The old file is kept in `results/second_look/faulty/`. The small models always give an answer, so their scores must not change. The stage 3 Gemma run uses the same handling.
