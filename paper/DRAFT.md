# When an agent's own notes blind it: view quality decides whether reading memory helps or hurts

*Working draft, 30 December 2026. Not peer reviewed, not submitted. All tests are finished.*

## Abstract
Agents that see the same place more than once usually read their earlier note, look again, and rewrite the note. We ask what the later looks are still worth. In three open vision-language models, on damaged satellite pictures and indoor photos, the answer depends on the first view. After a poor first view, two small models (2 to 3 billion parameters) stay near their first answer even though their later looks hold enough information to do 13 to 26 points better. After a good first view we find no consistent loss, and in one case ignoring the note is worse. A larger model (Gemma 4 26B) shows the loss on one set of indoor photos (15 points, 95% interval 5 to 25) and not on satellite pictures. Looking without the note and combining the answers outside the model, a known technique, recovers the loss. Saving how good the view was next to the note does nothing for the small models, but helps the larger one: 8.5 points (0.2 to 17.3) in a first test, 12.1 points (7.1 to 17.5) on 240 new places. In a simulated search task where the agent chooses where to look, the label missed its rule in the deciding model, and a plain list of all looks did better. Our combining method did not meet our own definition of "confirmed", because one no-harm check in one model landed on its limit.

## 1. Introduction
A robot passes a room in bad light and writes "bus interior". It comes back four times with better views. If it reads the note first, does it correct the mistake?

Writing notes independently of earlier ones is already published (StreamDuo, [2612.26075](https://arxiv.org/abs/2612.26075)), with gains below one point on ordinary video. We see gains above 20 points. This paper is about that gap: **when** reading one's own note hurts, and **which fix suits which model**.

What we add:
1. The quality of the first view decides whether reading the note hurts, on two kinds of picture, with rules fixed before each run.
2. A comparison of two fixes in small and larger models: combining looks outside the model, and saving view quality with the note.
3. All rules, failures and data are public, including the ideas that did not work.

What we do not claim as new: that models follow text over pictures, that small models ignore a stated reliability ([2610.32055](https://arxiv.org/abs/2610.32055)), independent notes, storing a reliability with a memory, or adding log-probabilities over views.

## 2. Setup
**Pictures.** Satellite test pictures and Places365 indoor photos. Each place is seen five times, damaged by low resolution or noise at a poor, fair or good level. Four answer options.

**Models.** Qwen3-VL-2B and InternVL3-2B, run locally; Gemma 4 26B through a free hosted service. Gemma's probabilities are the ones it states. A reply without an answer counts as a guess (.25).

**Ways of using memory.**
- *Read*: read own note, look, rewrite (the usual design).
- *Combine*: look without the note each time and add up log-probabilities, equally or with blurry looks counted less.
- *Tag*: like *read*, but the note says how good its view was, as a number or in words.
- *Vote* and *newest look*: simple rivals.

**Statistics.** 95% bootstrap intervals over places. Rules for each test were pushed to the public repository before its run.

## 3. Results
### 3.1 A poor first view does the damage
![Accuracy gained by not reading the note](figure1.png)

*Figure 1. Gain from combining looks without the note, compared with reading it. Satellite: equal weights; indoor: blurry looks count less. Gemma's satellite value comes from an earlier set in which the first view was always poor.*

On satellite pictures the gain after a poor first view was larger than after a good one by .23 (.14 to .32) in Qwen and .22 (.14 to .31) in InternVL. On indoor photos, not reading the note gained .21 and .26 after a poor first view, and changed nothing measurable after a good one (-.006 in both). A second fresh set of 160 indoor places gave .24 and .22; this comparison was not one of that test's fixed rules.

In the small models it is not only an effect of one-word notes. With free-text notes and a question asked only at the end, separate notes beat a rewritten one by .15 (.07 to .23) and .13 (.05 to .21). It is not shown in Gemma (80 places, +.02, -.10 to .14), which changed its note after almost every new picture. By our plan, the effect with free-text notes is therefore claimed for the small models only.

### 3.2 The larger model
Gemma repeats a wrong note over a picture it reads correctly about as often as the small models do (84%, 76 to 92). On satellite pictures that cost it little (+.03, -.06 to .11). On indoor photos it cost .15 (.05 to .25) in the confirmation, .083 (-.008 to .173) in the second set and .154 (.095 to .214) on 240 new places. We do not know why satellite pictures differ.

### 3.3 Which fix suits which model
| After a poor first view, second indoor set | Qwen 2B | InternVL 2B | Gemma 26B |
|---|---|---|---|
| Read plain note | .438 | .463 | .544 |
| Read note + number | .438 | .444 | .629 |
| Read note + words | .431 | .456 | .633 |
| Combine outside the model | **.675** | **.681** | .627 |

The small models repeat a poor-view note 88 to 97% of the time, tagged or not. Gemma's repeats of a poor-view note fall from 79% to about 43% once it is tagged, while it keeps following notes from good views. The tag's gain passed the fixed rule (+.085, .002 to .173), but only just: without places that had an empty reply, the interval includes zero.

**Repeat on 240 new places** ([`RESULTS8`](../second_look/RESULTS8.md)). This time the result is clear. Plain note .525, a neutral extra sentence .554, the tag in words .646, combining outside .679. The tag beats the plain note by .121 (.071 to .175) and the neutral sentence by .092 (.042 to .142), so what it says matters. One rule failed: the tag is not shown to be within .05 of combining outside (-.033, -.090 to .022).

### 3.4 What a simpler method achieves
Counting blurry looks less is not shown to beat equal weights in any model. For Gemma, a plain vote is not shown to be worse either. In the satellite test, simply using the newest look was not clearly worse than combining. Keeping all the pictures scored highest in the small models, so all of this matters only when pictures cannot be kept.

### 3.5 When the agent chooses where to look
In a simulated building, a text-only planner (Gemini 3.5 Flash-Lite, 40 worlds, 8 days) picks four of twelve rooms to search each day. With notes that say only "medicine here" or "no medicine here" it found 1.57 a day; with every look, its day and its view quality, 1.89 (+.32, .19 to .47). A second Gemini model agrees (+.40, .26 to .54). A follow-up on 40 new worlds asked whether the view quality or the history helps ([results](../self_sealing/RESULTS2.md)). Gemini 3.5, which decides, found 1.72 a day with the short note, 1.88 with the view quality added and 2.02 with a list of every look without view quality. The label missed its rule (+.15, -.01 to .30); in the second model it passed (+.27, .14 to .41). The list beat the label in both (.15, .01 to .28, and .16, .04 to .28). So we do not claim the label for an agent that chooses where to look.

## 4. What failed
- *Wrong "nothing here" notes survive because they stop the agent looking.* With full notes, the planner left 23 of 61 missed rooms unfound, a sensible fixed rule 24 of 61. Not a special weakness of the model ([`results`](../self_sealing/RESULTS.md)).
- *The label in a search task.* It missed its rule, and a plain list of looks did better.
- *Writing a note loses doubt.* Our first hypothesis; it failed its rule.
- *The no-harm check.* After a good first view, InternVL's interval reached exactly -.050, the limit. We therefore do not call the method confirmed.
- *Planted objects.* Pasting an object into the agent's own poor view to test its "not there" was no better than guessing. The model's own yes/no probability did far better (AUC .86 in both small models).
- *An agent grading its own memory overrates itself.* Dropped after a simulation showed the opposite.

## 5. Related work
See [`docs/RELATED_WORK.md`](../docs/RELATED_WORK.md). Closest: StreamDuo ([2612.26075](https://arxiv.org/abs/2612.26075)) on independent notes; [2606.08277](https://arxiv.org/abs/2606.08277) on robot memory from several views; [2605.12978](https://arxiv.org/abs/2605.12978) on repeated rewriting; [2503.02199](https://arxiv.org/abs/2503.02199) on text over pictures; MMA ([2602.16493](https://arxiv.org/abs/2602.16493)) and PolarMem ([2602.00415](https://arxiv.org/abs/2602.00415)), which already attach reliability to stored memories, from source, age, agreement or the model's own repeated answers. Ours comes from the view itself, and we test it when the agent looks again. NoteVLA ([2612.33253](https://arxiv.org/abs/2612.33253)) reports robots acting on wrongly written notes, a real case of the harm studied here. KEEPER ([2610.41482](https://arxiv.org/abs/2610.41482)) already names the persistence of wrong claims in rewritten text memories, and [2601.04073](https://arxiv.org/abs/2601.04073) shows that models rarely correct a wrong statement in their own reasoning about a video. Last search: 30 December 2026, not exhaustive.

## 6. Limits
- Damage is made by computer, and its level is given to the agent, not measured.
- Four fixed options; most tests use one-word notes.
- One larger model, 80 to 240 places per test. The models differ in more than size, so "small against large" is a guess at the cause.
- No robot. The agent chooses where to look only in a text-only simulation with miss rates that we chose.
- Everything ran on free or local models.

## 7. Conclusion
A note is a poor thing to read before looking again if it came from a poor view. Combining the looks outside the model helped every model on indoor photos. If the model must read its note, save how good the view was: that repairs much of the harm in the larger model and none in the small ones. This did not carry over to an agent that chooses where to look, where a list of every look did better. Do not let one rewritten note replace the separate looks.

**Code and data.** Rules and results per stage: [`second_look/`](../second_look). Figure: `python paper/figure.py`.
