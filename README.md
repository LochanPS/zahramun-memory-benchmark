# When an AI's own notes blind it

**Author:** P. S. Lochan · **Status:** December 2026, paper finished, not yet submitted, not peer reviewed

An AI agent sees a place badly, writes a wrong note, and comes back for a better look. If it reads its own note first, does it correct the mistake?

**After a poor first look, often not. After a good first look, we find no consistent cost.**

![Accuracy gained by not reading the note, for three models and three tests](paper/figure1.png)

*How much accuracy improves when the model looks again without reading its note. Blue: the first look was poor. Orange: it was good.*

- **Two small models mostly repeat their note.** After a poor first look, looking without it and combining the answers outside the model gained 13 to 26 points. On indoor photos this helped the larger model too.
- **A larger model also has a simpler fix.** When its note said how clear the view was, Gemma 4 26B went from 53% to 65% on 240 new places. This repeats a first, narrow result (54% to 63%). It does nothing for the small models.
- **The combining method is not confirmed.** One no-harm check landed exactly on its limit, and we did not relax the rule.

**Read more:** [draft paper (PDF)](paper/arxiv/main.pdf) · [one-page summary](paper/ONE_PAGE.md) · [related work](docs/RELATED_WORK.md) · [every number and its command](docs/RESULTS_MANIFEST.md)

---

## How the project got here

One question runs through everything: **what happens when an AI loses the information it needs, but carries on as if nothing is wrong?** Three studies followed from it. Each one's result, or failure, set up the next.

```mermaid
flowchart TD
    A["<b>Study 1. Damaged senses</b><br/>Can memory make up for bad observations?"] -->|"Short memory is enough for noise.<br/>But does the agent know its input is bad?"| B["<b>Study 2. Confident failure</b><br/>Can a model tell when it can no longer see?"]
    B -->|"Our check failed on new data:<br/>damaged is not the same as at risk"| C["<b>Quick tests of memory ideas</b><br/>Repair limits, lost doubt"]
    C -->|"Both ideas failed, but plain notes<br/>almost never say how unsure they are"| D["<b>Study 3. An AI's own notes</b><br/>When does a note stop it from correcting itself?"]
    D --> E["<b>The paper</b><br/>The first look decides,<br/>and the right fix depends on the model"]
```

| Study | Dates (2026) | Main result | Outcome |
|---|---|---|---|
| [1. Damaged senses](#study-1-damaged-senses) | 21 Nov to mid-Dec | Short memory is enough for noise; long gaps need attention | Finished, a study on its own |
| [2. Confident failure](#study-2-confident-failure) | Mid to late Dec | Models stay sure while wrong; our check failed its confirmation | Finished, a negative result |
| [3. An AI's own notes](#study-3-an-ais-own-notes) | From 26 Dec | A poor first look decides whether reading the note hurts | **The paper**, tests finished |

---

## Study 1: damaged senses

**Question.** When an agent's observations are damaged, how much does memory help, and how far is it from the best possible?

**First attempt.** The project began as *Zahramun*, a dungeon game in which the agent's view of the world slowly eroded ("Memory Drought"). In a go/no-go check, the simplest agent won only 6% of games at the easiest setting after 200,000 steps. The game was too hard to learn, so it could not show what damaged memory does. [The environment is still here](docs/RL_ENVIRONMENT.md).

**What replaced it.** A small target-finding task with five kinds of damage: noise, decay, masking, position drift and blackout. Each agent is compared with a near-optimal estimator (Kalman or particle filter).

Share of games won at the strongest damage tested:

| Damage | No memory | Last 4 frames | LSTM | Transformer | Near-optimal |
|---|---|---|---|---|---|
| Noise | .71 | **.75** | .47 | .49 | .93 |
| Decay | .65 | **.75** | .61 | – | 1.00 |
| Masking | .34 | **.46** | .29 | – | 1.00 |
| Drift | .37 | **.42** | .21 | – | .47 |
| Blackout, 16 steps | .18 | .22 | .21 | **.45** | 1.00 |

| Noise: the signal is there, but damaged | Blackout: the signal disappears |
|---|---|
| ![Win rate against noise for four agents](docs/assets/beacon_noise_4agent.png) | ![Win rate against blackout length for four agents](docs/assets/beacon_blackout_4agent.png) |

- **If the signal is damaged but present,** the last four frames are enough. Bigger memory did worse.
- **If the signal disappears for longer than that,** only the Transformer kept some of it, and it still lost more than half its games.
- **On the public POPGym benchmark,** short memory was again best under noise. At gaps of 32 steps or more, every agent failed.

![The same comparison on POPGym](docs/assets/popgym_external_validity.png)

**Limits.** 3 to 10 training runs per setting. The Transformer's lead over the LSTM in blackout is consistent, but the intervals overlap. "–" means not reported here.

**What it led to.** The agents kept acting on bad input. Could a model at least *know* that its input had gone bad?

*Details: [report, section 2](docs/REPORT.md) · [summary tables](results/beacon_SUMMARY.md) · [POPGym](results/popgym_findings.md)*

---

## Study 2: confident failure

**Question.** Can a model notice that its evidence is no longer good enough, for damage it has never seen?

**The problem is real.** A satellite image classifier fell from 97% to an average of 41% correct over seven standard kinds of image damage. Under the heaviest noise it was right 9% of the time, and wrong while at least 90% sure on 91% of images. The usual repair, temperature scaling, did not help on damaged images.

![Accuracy and calibration error under seven kinds of damage](docs/assets/track_c_eurosatc.png)

It was not only images. With documents, one of the two language models tested in full invented an answer to every question that the text could not answer (20 questions, three runs). Checking answers against the text cut that to 31.5%.

**The check we built.** Trust an answer only as much as the *worst* of several warning signs. A *silent error* is an input that is accepted and answered wrongly.

| Silent errors | Plain model | Our check |
|---|---|---|
| Development: small network, unseen noise | 69% | 7% |
| **Confirmation: new images, stronger network, unseen noise** | **1.2%** | **2.7%, worse** |
| Same confirmation run, heavy pixelation | 16.5% | 0.1% |

![Development result by method and kind of damage](docs/assets/damage_aware_eurosat_scratch.png)

*Development data only. The gain under noise did not carry over to the second dataset.*

**Why it failed: damaged is not the same as at risk.** The stronger network still read about 90% of the noisy images correctly, so refusing them only lost good answers. A second version that asked "does this damage matter for this decision?" passed a development test on images but failed on agents with memory.

**What it led to.** When does bad input really do harm? One answer is when it is *written down and believed later*. That took the project back to memory.

*Details: [report, sections 3 and 4](docs/REPORT.md) · [plan and fixed rules](docs/RESEARCH_PLAN.md) · [confirmation run](results/track_c_damage_aware/resisc45_resnet50.md)*

---

## Between studies: ideas that failed

| Idea | What happened |
|---|---|
| Is there a damage level beyond which an agent cannot repair its own memory? | No limit seen up to 50% damage, and similar limits were already published. [Results](memory_threshold/RESULTS.md) |
| Does writing something down erase the model's doubt? | Held in one of three models; the rule needed two. [Results](doubt_memory/RESULTS.md) |

The second failure left a clue: **only 1 of 312 plain notes on damaged images contained a word of doubt.** Whoever reads such a note cannot tell that it came from a bad look.

---

## Study 3: an AI's own notes

**Question.** When do an agent's own notes stop it from correcting a mistake, and which fix suits which model?

**Set-up.** An agent sees the same place five times. Each look is damaged a little or a lot. The usual design reads the old note, looks, and rewrites the note. We compare that with looking *without* the note.

### How the finding came together

| Step | Finding | |
|---|---|---|
| 1 | With the usual design, four more looks added almost nothing for one small model | [results](second_look/RESULTS.md) |
| 2 | The same happens with free-text notes in the small models: +15 and +13 points for separate notes. Not shown in Gemma (+2, -10 to +14) | [results](second_look/RESULTS3.md) |
| 3 | **The first look decides.** Large gains after a poor first look; after a good one, ignoring the note can even hurt | [results](second_look/RESULTS4.md) |
| 4 | Small models ignore a statement of how reliable the note is. Gemma uses it | [results](second_look/RESULTS5.md) |
| 5 | Confirmation on indoor photos: large gains again, but one no-harm check missed | [results](second_look/RESULTS6.md) |
| 6 | Saving how clear the view was helps Gemma, not the small models | [results](second_look/RESULTS7.md) |
| 7 | **It repeats on 240 new places** (53% to 65%), and what the label says matters | [results](second_look/RESULTS8.md) |

Step 3 came from a puzzle. A [published method](https://arxiv.org/abs/2612.26075) already writes notes without reading old ones, but gained less than 1 point on ordinary video. We saw up to 25. Asking why the two differ gave the main finding.

### Which fix suits which model

Accuracy after a poor first look and four more looks, on new indoor photos:

| | Qwen3-VL-2B | InternVL3-2B | Gemma 4 26B |
|---|---|---|---|
| Reads its plain note | 44% | 46% | 54% |
| Reads its note, marked "very unclear view" | 43% | 46% | **63%** |
| Looks without the note, combined outside the model | **68%** | **68%** | 63% |

Gemma again, on 240 new places: plain note 53%, a neutral extra sentence 55%, marked "very unclear view" **65%**, combined outside the model **68%**. The label is a cheap fix, but we cannot say that it is as good as combining outside: that rule failed.

### Side tests

- **Planted objects.** Pasting an object into the agent's own poor view, to test its "not there", did no better than guessing. [Dropped](planted/RESULTS.md).
- **Wrong "nothing here" notes.** We expected them to survive because they stop the agent from looking. With full notes, the model left 23 of 61 such rooms uncorrected, and a fixed rule left 24. The idea was dropped, but notes that kept every look with its day and view quality found 1.89 items a day, against 1.57 for a bare "yes" or "no". [Results](self_sealing/RESULTS.md).
- **Is it the view quality or the history?** On 40 new worlds, adding "from an unclear view" to the bare verdict missed its rule in the deciding model (+0.15 a day, -0.01 to 0.30). A plain list of every look did better than the label in both models. So the label is not claimed for agents that choose where to look. [Results](self_sealing/RESULTS2.md).

### What is new, and what is not

**Not new:** models trusting text over pictures, writing notes independently, reliability scores on memories, and adding up evidence over several looks. **What we add:** the quality of the first look as the condition that decides, and a comparison of fixes across small and larger models. [Related work](docs/RELATED_WORK.md) lists the closest papers.

### Limits

Damage made by computer, four answer options, mostly one-word notes (with free-text notes the loss was not shown in the larger model), and one larger model on 80 to 240 places per test. No robot, satellite or real clouds. The models differ in more than size, so "small against large" is a guess at the cause.

### Status

All tests are finished. Each was scored once, by rules already in this repository.

---

## How the work was done

- **Rules first.** From Study 2's confirmation run onwards, pass and fail rules were written down before each test.
- **Failures stay.** The main ideas that failed are listed above, and their results are kept.
- **Simple rivals.** Each method is compared with plain ones, such as a majority vote or just the newest look.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision transformers scikit-learn pandas pyarrow pillow matplotlib
python second_look/analyze_confirm.py    # score the saved answers of the confirmation test
```

Commands for every other number are in the [results manifest](docs/RESULTS_MANIFEST.md). The Study 1 environment has its own [guide](docs/RL_ENVIRONMENT.md).

## Where things are

| Folder | What is in it |
|---|---|
| [`paper/`](paper) | The paper, its figure and references |
| [`second_look/`](second_look) | Study 3: plans, code and results for each test |
| [`self_sealing/`](self_sealing), [`planted/`](planted) | Study 3: the two side tests |
| [`doubt_memory/`](doubt_memory), [`memory_threshold/`](memory_threshold) | The ideas between the studies |
| [`zahramun/`](zahramun), [`training/`](training), [`scripts/`](scripts) | Study 1 environment and training; Study 2 code |
| [`track_e/`](track_e) | Study 2: question answering over documents |
| [`results/`](results) | Raw model answers, tables and figures |
| [`docs/`](docs) | Full report, plans, limits and related work |

## Cite

See [`CITATION.cff`](CITATION.cff), or use "Cite this repository" on GitHub. [MIT license](LICENSE).
