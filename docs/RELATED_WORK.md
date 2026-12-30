# What is already known, and what is left for this project

Written 27 December 2026, searched again on 30 December. arXiv papers checked in full text or in the relevant sections, unless marked *abstract only*. The search is not exhaustive.

## Closest work

| Paper | What it already shows | What that leaves |
|---|---|---|
| [StreamDuo, 2612.26075](https://arxiv.org/abs/2612.26075) | Writing each note without reading earlier notes stops errors spreading. Gains of 0.16 to 0.77 points on video benchmarks | *When* it matters: a bad first view of a place that is seen again. We measure losses of about 20 points there in small models |
| [How Much Do You Trust A Dog?, 2610.32055](https://arxiv.org/abs/2610.32055) | Small text models (Qwen, Gemma 4 E2B) barely react to a hint's stated accuracy: from 5% to 95% the shift grows by 1.46 and 0.40 log-odds units, where Bayes' rule gives 5.89. Warnings do not remove it | Our stated-reliability result is the *same finding* for pictures and memory notes. It is a replication in a new setting. What we add: Gemma 4 26B, a larger model, does react sensibly |
| [Remember with Confidence, 2606.08277](https://arxiv.org/abs/2606.08277) | Robot memory: describe an object from several views, measure disagreement, look again at uncertain ones, prefer high-quality views, merge the descriptions with a language model | Does not study a model reading its own earlier note, or compare that with looking first |
| [Useful memories become faulty, 2605.12978](https://arxiv.org/abs/2605.12978) | Rewriting text memories again and again makes them worse | Pictures, and view quality as the cause |
| Words over pictures: [2503.02199](https://arxiv.org/abs/2503.02199), [2611.23127](https://arxiv.org/abs/2611.23127), [2610.19407](https://arxiv.org/abs/2610.19407), [2608.17205](https://arxiv.org/abs/2608.17205), [2609.32489](https://arxiv.org/abs/2609.32489) | Models follow wrong text over what the picture shows | The text here is the model's *own* honest note, not one planted by someone else |

## Added in the last search, 30 December 2026
- [KEEPER, 2610.41482](https://arxiv.org/abs/2610.41482) (*main parts read*): text-only agents that rewrite their memory. It names the persistence of wrong claims already in the incoming memory "self-consistency bias" and documents it in one trajectory, chosen afterwards. **So the idea that a rewritten memory keeps its own errors is not ours.** We measure it with pictures and ask when it happens.
- [Textual inertia, 2601.04073](https://arxiv.org/abs/2601.04073) (*main parts read*): a wrong statement is placed in a model's reasoning about a video. Models explicitly correct it in under 10% of cases. One reasoning chain and a planted error, not a stored note and a new look.
- [MemDoctor, 2611.21019](https://arxiv.org/abs/2611.21019) (*abstract only*): early errors in a multimodal memory survive to the answer; the fix traces and repairs the faulty stage.
- [Error reproduction, 2610.27406](https://arxiv.org/abs/2610.27406) (*abstract only*): wrong rules learned by an agent shape its next runs and are learned again.

None of these tests how clear the first view was, or a label that says so.

## The arithmetic is standard

Adding up class log-probabilities over several views is the usual way robot maps combine observations (see the [survey 2510.00783](https://arxiv.org/abs/2510.00783) and [Bayesian Fields, 2503.05949](https://arxiv.org/abs/2503.05949), *both seen in search summaries only*). Work on robot maps already says that a foundation model's confidence should be calibrated before it is added ([2606.00318](https://arxiv.org/abs/2606.00318), [2606.08666](https://arxiv.org/abs/2606.08666)). **We do not claim this method as new.**

## Also read (*abstract only*)
[Lucid, 2607.15657](https://arxiv.org/abs/2607.15657): attacks that plant false visual memories. [MemLens, 2605.14906](https://arxiv.org/abs/2605.14906): a benchmark where agents that save compressed notes lose visual detail. [PACMI, 2610.05732](https://arxiv.org/abs/2610.05732): marks notes that depend on outdated ones. [Survey of multimodal agent memory, 2610.19366](https://arxiv.org/abs/2610.19366).

## Reliability stored with memories (*main text read, 27 December*)
- [MMA, 2602.16493](https://arxiv.org/abs/2602.16493) gives each stored memory a score from its **source, age and agreement with other memories**, reweights what is retrieved, and abstains more. Tested on dialogue and fact-checking. So attaching reliability to a memory is **not new**. It does not use how clear the original view was, or study an agent that looks again.
- [PolarMem, 2602.00415](https://arxiv.org/abs/2602.00415) asks the model several times what a picture contains and stores *has*, *does not have* or *uncertain*. Its reliability comes from the model's own answers. Again no repeated look at one place.
- [NoteVLA, 2612.33253](https://arxiv.org/abs/2612.33253): robots that keep written notes. One of its two main failures is a step wrongly noted as done, after which the robot works "from an incorrect memory"; a separate model that checks before-and-after pictures removes many. A real case of the harm we measure, with a different cause and fix.
- [Memory for Attention, 2607.23797](https://arxiv.org/abs/2607.23797): when a robot often fails to see, its memory of an object becomes no better than a general guess.

*Seen in search summaries only:* [2512.18489](https://arxiv.org/abs/2512.18489), [2610.29331](https://arxiv.org/abs/2610.29331), [2507.00310](https://arxiv.org/abs/2507.00310) (how language models update beliefs), [ManimAgent, 2606.30296](https://arxiv.org/abs/2606.30296) (names self-confirming memories as a risk).

## What we can claim, now that all tests are finished
1. **When reading your own note hurts.** It depends on the first view: a large loss after a poor one, none after a good one. Shown with fixed rules on two kinds of picture.
2. **An agent does not need to read its notes to use them.** Robot-map arithmetic, applied to a model's own looks, recovers the loss in small models after a poor first view. After a good one we saw no loss, but the fixed no-harm rule was missed in one of the two models ([`RESULTS6`](../second_look/RESULTS6.md)).
3. **The fix depends on the model.** Small models ignore a stated reliability; a larger one uses it. A view-quality label on the model's own notes helped the larger one, narrowly at first ([`RESULTS7`](../second_look/RESULTS7.md)) and clearly on 240 new places ([`RESULTS8`](../second_look/RESULTS8.md)). It is not claimed for an agent that chooses where to look: there the label missed its rule ([`RESULTS2`](../self_sealing/RESULTS2.md)).

We found no earlier paper with 1 or 3 in this form. Not claimed: that models follow text over pictures, that they ignore stated accuracy, that notes should be written independently, or the arithmetic itself.
