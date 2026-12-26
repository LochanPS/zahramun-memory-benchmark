# Is the memory-threshold idea new?

26 December 2026. A check on [`MEMORY_THRESHOLD.md`](MEMORY_THRESHOLD.md).

## Verdict: partly done. Drop the headline question; a narrower one looks open.

- **"Is there a threshold?" is no longer distinctive.** A measured threshold already exists for a store an agent writes to itself (2609.25052), and another for repeated self-correction (2604.22273).
- **"Shared mistakes limit voting" is known**, with measurements and theory (2605.29800, 2607.13918).
- **Not found:** anyone who keeps several copies of an agent's memory, damages them continually, lets a language model repair them, and predicts survival time from single repairs.

**How far I read.** arXiv was blocked, so I read **no paper in full**. "Abstract" means the abstract on Hugging Face. "Search summary" means a search tool's summary of excerpts, which can be wrong. "Not found" means not found by about 20 searches, not proof of absence.

## Closest papers

| Paper | What it showed | What it seems to leave open | Read |
|---|---|---|---|
| [2609.25052](https://arxiv.org/abs/2609.25052) Self-Cleaning and Captured Anyway. **Closest** | An agent's own false records can take over its store. A measured copy probability against a critical value (1/k in the simplest case, k = records retrieved) gave the direction of drift in 353 of 360 real-fact runs | Append-only stores; untested where records are removed. I saw no replicated copies under outside damage | Search summary |
| [2604.22273](https://arxiv.org/abs/2604.22273) Self-Correction as Feedback Control | Repeated self-correction as a two-state chain: rate of fixing against rate of breaking, with a stability threshold | One answer being revised; no copies, no outside damage | Search summary |
| [2604.18245](https://arxiv.org/abs/2604.18245) Correction and Corruption | The same two rates, measured once, predict the accuracy change from one step | Long runs; memory | Search summary |
| [2607.13918](https://arxiv.org/abs/2607.13918) Partially Correlated Verifier Cascades | Theory: shared blind spots cap reliability however many checks are added; repeated verdicts can measure this. Tests were synthetic | Checks on one answer, not a memory damaged and rewritten over time | Abstract |
| [2605.29800](https://arxiv.org/abs/2605.29800) Nine Judges, Two Effective Votes | Nine models gave about two independent votes' worth of information; cleverer vote-counting barely helped | One-off judging, no memory | Abstract |
| [2606.18121](https://arxiv.org/abs/2606.18121) Reliability of Networks of AI Agents | A recovery threshold for agent networks, using error-correcting-code theory | Confidently wrong and correlated errors are outside its theory | Search summary |
| [2511.09030](https://arxiv.org/abs/2511.09030) Million-Step Task, Zero Errors | Voting at every small step carried a task past a million steps | Voting on steps, not on a decaying memory | Abstract |
| [2605.12978](https://arxiv.org/abs/2605.12978) Useful Memories Become Faulty | Repeated rewriting first helps, then harms, sometimes below having no memory; raw episodes stay competitive | No copies, no survival prediction | Abstract |
| [2608.22752](https://arxiv.org/abs/2608.22752) The Compaction Cliff | About half of safety rules survived one compaction and a tenth survived five; treating knowledge by type helped | No voting between copies | Search summary |
| [2608.10502](https://arxiv.org/abs/2608.10502) Faulty Memories to Corrected Actions | Tracing and rolling back a faulty memory recovered 85.3% of cases, but errors often came back | Repair after a fault, not under constant damage | Search summary |
| [2609.29545](https://arxiv.org/abs/2609.29545) ERRAND | Spends a limited budget on rechecking the stored items worth most; beat eager rechecking | Stale facts, not faulty repair. **It largely covers "spend repair where it matters"** | Search summary |

The other papers named in the brief are less close: [2607.08032](https://arxiv.org/abs/2607.08032) (abstract; says repeated compaction is almost never measured), [2606.29178](https://arxiv.org/abs/2606.29178) (abstract; which memories to keep under noisy writes) and [2611.21019](https://arxiv.org/abs/2611.21019) (search summary; finds which memory stage failed, then repairs it). I found age-of-information and restless-bandit scheduling only outside agent memory.

## A problem in our own toy model

**The 0.36 "wall" is built in, not discovered.** A quarter of a 2% repair error is a 0.5% chance per step that every copy goes wrong together. Surviving 200 steps then has chance 0.995^200 = **0.367**, however many copies there are. I rebuilt the toy, guessing ten possible wrong values per fact, and got close to the table (0.37 at 15 copies).

- If shared mistakes happen at any steady rate above zero, and nothing outside can restore the fact, **no damage rate is safe forever**. There is a lifetime of roughly 1 / (shared-mistake rate): here about 200 steps.
- Even with independent mistakes, a fixed number of copies only buys a longer life, not an endless one.
- "40-50%" is not a constant of nature. It moves with the number of copies and how varied the wrong answers are.

## The narrowest claim that would still be new

> When a language model repeatedly repairs several damaged copies of its own memory, the rate at which **all copies acquire the same mistake**, measured on single repairs, predicts how long a fact survives, and beats predictions from average repair accuracy. Making repairs differ extends that life only as far as it lowers this rate.

**A sharper test:** facts probably differ, with a few having high shared-mistake rates. If so, a single average rate will predict too little long-run survival, because the fragile facts die early and the sturdy ones remain. Per-fact rates should predict better. The survivorship idea comes from 2607.13918; applying it to memory lifetime is what I did not find.

## The strongest objection

**"Files do not rot. Keep the original log, or an exact copy with a checksum, and the problem disappears. You created the damage by rewriting."** This is serious, and 2605.12978 supports it.

*Answer:* do not argue; test it. Make the raw log and "never rewrite" main baselines at equal total cost, counting storage, reading and repair. Restrict the claim to cases where the original is gone, too large to reread, or already wrong when written. A checksum shows that text changed, not that a summary was false. **If the raw log wins everywhere at equal cost, stop.**

*Second objection:* "this is textbook common-cause failure." Agreed for the formula. The contribution must be the measurement on real models and a prediction that could have failed.

## Recommended changes

1. **Replace the question** with: *"How long can an agent's self-repaired memory last, and can we predict it from single repairs?"* Speak of lifetime, not a survival threshold.
2. **Cite von Neumann as background**, and do not claim the voting limit as a finding.
3. **Drop "spend repair on what matters"** as a contribution; use ERRAND as a comparison.
4. **Run the cheap killing test first:** a few hundred facts, single repairs only. Do copies share the same wrong value more often than independent mistakes would? If not, stop.
5. **Then fix the predictions in writing before the long runs.** Compare average accuracy, one shared rate, and per-fact rates, on facts not used for fitting.
6. **Use natural damage** (real repeated summarising) as well as injected noise, and more than one model.
7. **Read 2609.25052 and 2604.22273 in full before any experiment.** If either covers replicated copies with shared errors, this verdict moves to "done".

## Added later the same day, after arXiv access was opened

**How far this reading went:** full texts were downloaded and searched for the overlapping parts, not read line by line.

| Paper | What it means for us |
|---|---|
| [2605.26302](https://arxiv.org/abs/2605.26302) "Your Agents Are Aging Too" (AgingBench, listed as NeurIPS 2026) | **The closest paper overall; the first check missed it.** It measures how agent memory degrades over 50-200 sessions, across 10 memory systems and 6 models. "Does memory degrade, and how?" is therefore taken. Version 1 computes half-lives *after* the run. A word search of versions 1 and the latest found no forecasting. |
| [2609.25052](https://arxiv.org/abs/2609.25052) | Append-only store: "writing never deletes". It predicts the *direction* of drift, not how long a fact lasts. |
| [2604.22273](https://arxiv.org/abs/2604.22273) | A two-state chain for revising one answer, with a stop-or-continue rule. No copies, no outside damage. |
| [2604.18245](https://arxiv.org/abs/2604.18245) | Finds that chaining measured one-step rates roughly matches direct measurement. This is the nearest method to ours, on answers and not on memory. |
| [2609.32035](https://arxiv.org/abs/2609.32035) | Turning reasoning on makes a model's wrong answers coincide more often. This weakens "better models repeat their mistakes" as a claim of our own. |
| [2611.25123](https://arxiv.org/abs/2611.25123) GrepMem | A plain full log plus text search scored 95-97% against at most 21% for lossy memories on one benchmark. The "keep the log" objection is now strong and must be a main rival. |

**Updated verdict.** Measuring memory ageing is taken. **Forecasting it from a short test** was not found, and is the part our pilot supports.
Simple compounding (keep rate to the power n) is the obvious baseline: a forecast that cannot beat it is not a contribution.

**Two papers do try to forecast memory failure, by inspecting the stored text, and report mostly negative results:**
[2611.33184](https://arxiv.org/abs/2611.33184) (805 snapshots, 13 memory methods: no registered statistic gave reliable early warning; on new runs
56.9% of decisions on stable stores were false alarms and 18% of decisions after failure caught it) and
[2610.26433](https://arxiv.org/abs/2610.26433) (25 features, no better than a question-difficulty baseline).
Neither was seen to test the *process* that rewrites the memory, which is what our pilot did. The settings differ: they predict task
accuracy with real memory systems, while we predicted fact survival in a small artificial one. Our success there does not show we would succeed here.

**Proposed question:** *Can a short test of how an agent rewrites its memory forecast when it will forget, where inspecting the memory itself has failed?*
**Stop rule:** if the forecast does not beat simple compounding and stored-item count on unseen memory methods with free-text notes, stop.
