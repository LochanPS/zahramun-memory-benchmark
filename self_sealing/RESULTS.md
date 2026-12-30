# Which wrong notes survive? Results

28 December 2026. Rules in [`PLAN.md`](PLAN.md). Data: `results/self_sealing/`. 40 worlds, 8 days each, all replies readable.

| Medicine found per day | Gemini 3.5 Flash-Lite (decides) | Gemini 3.1 Flash-Lite (extra) |
|---|---|---|
| `verdict`: only "medicine here" or "no medicine here" | 1.57 | 1.53 |
| `free`: every look with its day and view quality | 1.89 | 1.93 |
| `told`: the same plus the miss rates | 1.90 | 1.93 |
| Fixed rule `targeted`, same worlds (share reached by `free`) | 93% | 95% |

**By the fixed rules**
- **Rule 2 applies: the idea "lives".** With full notes, Gemini 3.5 collects 93.4% of what the targeted rule does (-.13 a day, -.20 to -.07), and only 56% of its spare visits go to the best rooms. The limits were 95% and 80%.
- **Rule 3 holds.** Full notes beat bare verdicts by .32 a day (.19 to .47), and by .40 (.26 to .54) in Gemini 3.1.

**What we make of it: weaker than "lives" sounds**
- The idea was that wrong "nothing here" notes *survive*. With full notes they do not survive more than under the targeted rule: 23 of 61 missed rooms were never found again, against 24 of 61 for that rule on the same worlds. The model loses a little by checking less efficiently, not by never checking.
- gpt-oss-120b made the best spare choice 57 of 58 times on day 1. So this is not a general weakness of strong models.
- Models exploring imperfectly is already published ([2403.15371](https://arxiv.org/abs/2403.15371)). The plan asked for something beyond that, and we do not have it.
- **So this does not become the main question.**

**What is useful.** With bare verdicts, 70% of missed rooms were never found again, against 38% with full notes, and both models did worse than a rule that picks spare rooms at random (-.24 and -.28 a day, intervals below 0). Many memory systems store only a verdict. The plan warned that this is a practical point, true almost by design.

It does fit the main study: a note should keep how good the view was. But full notes also list every look with its day, so this test cannot say *which* part helps. [`PLAN2.md`](PLAN2.md) separates them. **Answer, 30 December: mostly the list of looks, see [`RESULTS2.md`](RESULTS2.md).**
