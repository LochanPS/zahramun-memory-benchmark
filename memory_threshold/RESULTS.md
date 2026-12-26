# Pilot results: does the memory threshold hold with a real language model?

**Verdict: change the question.** No threshold appeared, and for facts that code can compare, a plain vote beats every model repair by a wide margin.
One part held up well: **a cheap test of single repairs predicts how long a self-repaired memory lasts.**

![Figure](../results/memory_threshold/figure.png)

**What was tested.** 48 invented facts (codes, dates, places), each kept in 1-9 copies. For 20 steps every copy was damaged with probability p, then a small model
(Qwen2.5-0.5B) repaired the memory. *Survival* = share of facts still right, averaged over the 20 steps. Rules were fixed first in [`PLAN.md`](PLAN.md).

| claim | result | what happened |
|---|---|---|
| 1. Threshold: more copies help below some damage rate, not above | **Fail** | Crude damage: 9 copies beat 3 at p = 0.1 to 0.5, with no turning point. Realistic damage: a clear gain only at p = 0.2 (+0.13); above that, too uncertain to call. |
| 2a. Independent repairs make the same mistake at least 2x as often as chance | **Fail, narrowly** | Crude 1.9x (interval 1.3 to 2.4); realistic 1.9x (0.7 to 2.8, so not established) |
| 2b. Single repairs predict long-run survival **(the heart)** | **Pass** | Average error 0.04 over 64 settings (limit 0.10). Where each copy gets its own repair, counting shared mistakes cuts the error from 0.07 to 0.04 (gain 0.012 to 0.047). Real but small: ignoring them also stays under 0.10 |
| 2c. The two-number toy as first written | **Fail** | Error 0.12. It assumes a fixed mistake rate, but mistakes depend on how damaged the memory is |
| 3. Making repairs differ helps | **Fail** | New order and wording: no gain (-0.01). Adding a second model: +0.16, but no better than using that better model alone (0.00) |
| 4a. Model repair beats no repair | **Pass** | 5 copies: +0.05 (one repair for all) to +0.28 (with the second model) |
| 4b. Close to a plain vote in code | **Fail** | The vote is ahead by 0.17 to 0.40 |
| 4c. Beats a safe raw log read once | **Pass on paper only** | The 0.5B model reads the log right 32% of the time, often picking the older entry. Checked afterwards: the second small model gets 44 of 48 (92%), better than any model repair at p = 0.2 |

**Equal cost.** Reading 9 notes per step, one repair of 9 copies beats separate repairs of 3 copies by 0.19: spend on copies, not on repeated repairs.
A log that is damaged like the copies and never repaired is read right at most 15% of the time by step 20 at p = 0.1.

## What surprised me

- **The model hardly ever spoils a clean memory** (3 or more copies: 0 wrong in 600 single repairs). It fails when copies disagree, sometimes copying the odd one out:
  with one crudely damaged copy it wrote a wrong note 17% of the time with 3 copies, 6% with 5, and still 2% with 9. *(Looked at afterwards.)*
- **The better models repeated their mistakes more.** When one repair was wrong, a second gave the same wrong value 25% of the time (0.5B, 5 copies, crude damage),
  50% for the second model, and 63-87% for a 1.5B model (9 and 3 copies). This is a lead, not a finding: at the same temperature a better model is also simply more repeatable.
- **The 1.5B model was not clearly better at repair** (p = 0.2 only, 30 facts). Its survival was predicted with error 0.05.

## Limits

- **Weak models.** All are 1.5B or smaller. This could explain the poor repairs, the gap to the vote and the failed log reading.
- **The range was too short for claim 1.** Stale copies agree with each other, so in theory a vote only turns at about p = 0.67; I stopped at 0.5. "No threshold seen" is not "no threshold exists".
- **The task favours the vote.** Every note has one value that code can read. Free text is where a model might earn its cost, and it was not tested.
- Predictions were too hopeful for light, crude damage (worst case 0.82 predicted, 0.63 seen); lightly damaged memories were thinly sampled. Test facts came from the same templates as the single-repair facts.
- Lossy summaries were template sentences, not written by a model. 48 facts give about +-0.1 per setting.
- **Changes on the way,** before outcomes were looked at and logged in the plan: 48 facts, not 60; after a time limit killed unsaved jobs, second model + crude damage and the 1.5B check ran at p = 0.2 only.
  It took about 3 h 40 min, not two hours.
- Related work was seen only as search summaries: arXiv 2609.25052 already reports that a majority check fails once most of a store is false. Read it before claiming anything new.

## What I would do next

1. **Drop** the threshold as the headline, and rewording prompts as the cure.
2. **Keep** the forecast: *can a few hundred single repairs tell you how long an agent's self-maintained memory will last, and which upkeep to choose?* Test it on free-text notes that code cannot vote on,
   against a raw log with a capable reader.
3. **Check first, cheaply:** do better models repeat their mistakes more once temperature is matched? If so, re-asking buys less as models improve: a distinctive result.

`memory_threshold/colab.py` runs the same pilot with 3B and 1.7B models on a free GPU. It was tested here only in tiny form on a CPU.
Numbers: `results/memory_threshold/summary.json`; added checks: `extra.json`, `extra_log_*.json`.
