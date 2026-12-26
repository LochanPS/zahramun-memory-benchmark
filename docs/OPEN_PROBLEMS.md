# Open problems in agent memory: what is crowded, what is open

26 December 2026. A scan to choose this project's question. **Proposal, not yet agreed.**

**How this was done.** arXiv keyword searches (abstracts), plus about 35 papers downloaded and searched for their own "open problem" and
"future work" statements. They were not read line by line. Counts depend on the keywords and include unrelated papers, so read them as
crowded / medium / thin only. "Not found" is not proof of absence.

## On "when will memory be beyond help?"

One exact point cannot be named. It changes with the model, the memory design, the kind of fact and the damage, and "beyond help" only
means something once we say which help is available (the original source, another copy, or a fresh look). Two papers that looked for warning signs
in stored memory got mostly negative results (2611.33184, 2610.26433). At best one can give odds for a stated setup. This is no longer the proposed headline.

## The map

| Problem | Keyword hits | State | What authors say is still open |
|---|---|---|---|
| Compaction (shrinking memory) | ~390 | Crowded | How to guarantee safety-critical records survive (2603.07670) |
| Forgetting and deletion | ~240 | Crowded | Deletion reaching every derived copy (2606.30306) |
| Memory poisoning (attacks) | ~135 | Crowded | Long-horizon attack propagation (2608.16843) |
| Stale memory | ~110 | Filling fast | Multi-step cascades (2605.06527) |
| Context rot | ~70 | Medium | How models actually fail; whether results hold outside search (2606.29718) |
| Fixing conclusions built on a wrong memory | ~7 for "cascading memory invalidation" | Small, filling fast since May 2026 | Free-form summaries, shared memories (2611.35443) |
| Rollback after corruption | ~36, few on topic | Thin | Only 27 of 435 coded works expose rollback; none found reporting recovery success or cost (2606.30306) |
| **Bad perception becoming lasting memory** | **0-4, one on topic (an attack paper)** | **Thinnest found** | See below |

## The gap that matches this project

The survey *Seeing, Maintaining, and Learning* (2610.19366, 14 October 2026), Section 8, says evaluation should "introduce controlled
corruptions alongside naturally noisy trajectories", test "whether memory preserves uncertainty, requests clarification, or abstains", and measure
robustness "across both memory formation and later reuse, since an unnoticed perceptual error can persist long after the original
observation has disappeared."

**Proposed question:** *When an agent sees something badly and writes it down, does the doubt get written down too? If not, how far does the error spread, and what is the cheapest way to stop it?*

**Hypothesis (untested):** doubt is lost at the moment of writing. A blurry image that the model is unsure about becomes a plain sentence, and later steps treat it as fact.

**Possible solution:** store each memory with how well it was seen and a link to its source; when a decision depends on a weak memory, look again, ask or abstain; when a memory proves wrong, recheck what was built on it.

## Closest work

| Paper | Overlap | What it seems to leave open |
|---|---|---|
| 2606.08277 Remember with Confidence | **Closest.** Scores uncertainty of robot object memories from several views and looks again | Its limitations: views can agree on the same mistake. No controlled image damage or spread through later memories seen |
| 2607.15657 Lucid | Tiny deliberate image changes corrupt lasting memory | Attacks, not ordinary bad images |
| 2605.14906 MemLens | Memory agents lose visual detail when storing | Its images are filtered to exclude extreme blur |
| 2606.22030 Nous | Belief-based text memory helps only when source reliability is supplied | Text conversations |
| 2611.02056 | Perception limits what is in an embodied agent's memory | No controlled damage seen |

## Main objections

1. **"Just keep the image."** Must be a main rival. It does not help if the image itself was bad, and it costs storage and rereading.
2. **"Robotics has modelled uncertain maps for decades."** True for geometry. The claim must be about language-model memory written as text.
3. **"Bad images give bad answers; obvious."** The contribution must be what memory *adds*: compare the same bad image answered at once and answered later from memory.
4. The gap was published in October 2026, so others may be working on it.

## First test and stop rule

Same images, clean and damaged at several levels. Measure (a) doubt when answering directly from the image, (b) doubt left in the written memory, (c) errors in later decisions that use it.
**Stop if** memory adds no meaningful extra confident error beyond answering directly. Fix the numbers in writing before running.
