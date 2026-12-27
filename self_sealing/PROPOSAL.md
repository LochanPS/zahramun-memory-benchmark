# Proposal: the mistakes that survive in an agent's memory are the ones that stop it looking

**Status: proposed 27 December 2026. Not tested on any real model.**

**Idea.** A wrong "there is something useful here" note corrects itself: the agent goes there and finds out. A wrong "nothing here" note is never corrected, because the agent never goes back. So over time memory fills up with one kind of mistake, even if every note was honest and every note is weighed perfectly. A better reader does not fix this, because no new evidence arrives.

**Ideas dropped in the same search**
- Keep only the useful pictures: crowded ([2608.00962](https://arxiv.org/abs/2608.00962), [2611.36644](https://arxiv.org/abs/2611.36644)).
- One look counted several times through copied notes: published ([2610.06192](https://arxiv.org/abs/2610.06192)).

**What is already known**
- The mechanism is old: the "hot stove effect" in people (Denrell and March, 2001; [2404.02591](https://arxiv.org/abs/2404.02591)). A [toy model of agent groups](https://arxiv.org/abs/2612.28195) uses it.
- A [survey of agent memory](https://arxiv.org/abs/2603.07670) names the risk with a one-line example, and [Belief Memory](https://arxiv.org/abs/2605.05583) keeps alternatives alive so the agent may return to them.
- [2608.25553](https://arxiv.org/abs/2608.25553): agents with a small checking budget rarely check the rule that matters. [2611.34915](https://arxiv.org/abs/2611.34915): a robot's missed detections, and how to withdraw a memory without claiming the object is gone.

**What we did not find** (search not exhaustive): a measurement in real model-driven agents of which kinds of wrong notes survive, whether stronger models escape it, or a recheck rule based on how poor the view behind a "nothing here" note was.

**Simulation** (`sim.py`): 40 places, 20 days, perfect weighing, one spare look a day.

| Spare look spent on | Missed items still missed | Useful places known |
|---|---|---|
| nothing | 100% (true by construction) | 55% |
| a random "nothing here" place | 78% | 65% |
| the place not seen for longest | 73% | 65% |
| the "nothing here" note most likely to be wrong | 56% | 77% |

False alarms were almost all corrected in every case. The numbers follow from rates we chose, so this shows only that there is room for a good recheck rule. The rule itself is standard search theory, not new.

**What would kill it.** Given a free spare look, a real model already rechecks its doubtful "nothing here" notes; or random rechecking does as well as the targeted rule; or an earlier paper has measured this.
