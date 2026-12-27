# New ideas, checked against published work

27 December 2026. Searches were not exhaustive. Most papers below were seen in search summaries or in part, not read in full.

| Idea | Verdict |
|---|---|
| **1. Wrong "nothing here" notes survive because they stop the agent looking** ([proposal](../self_sealing/PROPOSAL.md)) | Being tested. The mechanism is known in people, and language models are known to give up on good options in bandit tasks ([2403.15371](https://arxiv.org/abs/2403.15371)). Not found: a study of which wrong *memory notes* survive, or of view quality as the guide for rechecking |
| **2. "I couldn't tell" gets written down as "it's not there".** From a view too poor to judge, does a vision model write a false "absent" note? Does the next reader treat it as fact? | Partly taken: vision models rarely saying "can't tell" on blurred pictures is published ([2604.14799](https://arxiv.org/abs/2604.14799)). The memory part is not tested. Feeds idea 1: it would be the source of the notes that never get corrected. Nearby: [DO-Bench](https://arxiv.org/abs/2604.22822) studies models denying objects that are there. We found nothing that varies picture quality and separates "not visible" from "not present" in memory notes |
| **2b. Paste the object into the agent's own poor view and see if the model notices, before saving "not there"** ([plan](../planted/PLAN.md)) | **Tested and dropped:** worse than asking the model how sure it is, in both models ([results](../planted/RESULTS.md)) |
| 3. An agent grades its memory only by the notes it rechecks, so it overrates itself | **Dropped.** In our simulation the opposite happened: its own score stayed near .7 while real accuracy rose from .84 to about .9 (`self_sealing/audit.py`) |
| 4. Notes written by one model and read by another | **Taken:** [2609.05339](https://arxiv.org/abs/2609.05339) |
| 5. Copies of one look counted as several | **Taken:** [2610.06192](https://arxiv.org/abs/2610.06192) |
| 6. Keep only the useful pictures | **Crowded:** [2608.00962](https://arxiv.org/abs/2608.00962), [2611.36644](https://arxiv.org/abs/2611.36644), [2611.32119](https://arxiv.org/abs/2611.32119) |
| 7. Bad lessons that recreate themselves through the agent's own actions | **Taken:** [2610.27406](https://arxiv.org/abs/2610.27406) |

**Possible single story from 1 and 2:** a poor view becomes a false "not there" note, and that is the kind of note nobody goes back to check. The solution to test: write "couldn't tell" as its own kind of note, and recheck those first.
