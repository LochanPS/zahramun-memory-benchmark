# Planted objects: how far can "it is not there" be trusted? Rules fixed before the test

**Idea.** Airport X-ray systems plant fake threats in bag images to check whether the screener would notice a real one (threat image projection). An agent can do the same before it saves "nothing here": paste the object into its *own* poor view, ask itself again, and see how often it notices. If it misses the planted ones, its "no" says little. The share noticed goes into the note. No correct answers are needed, and any model will do.

**Not claimed as new:** planting objects to test detectors ([1909.11508](https://arxiv.org/abs/1909.11508), [2001.05459](https://arxiv.org/abs/2001.05459)); that vision models rarely say "can't tell" on blurred pictures ([2604.14799](https://arxiv.org/abs/2604.14799)); recall measured with planted attacks ([2612.19168](https://arxiv.org/abs/2612.19168)). We found nobody using it at the moment of writing a memory note, view by view. The search was not exhaustive.

**Test** (`plant.py`). 480 COCO validation pictures, 24 kinds of object, half with the object (1 to 15% of the picture) and half without. Each view is damaged: poor, fair or good, by low resolution or noise. Models: Qwen3-VL-2B and InternVL3-2B. When a model says "no", 6 examples of the object from other pictures are pasted at random places, damaged the same way, and the question is asked again.

**Difficulty** was checked on 96 other pictures without planting (Qwen; objects found: poor about .3, fair .8, good .95).

**Among the "no" answers, which are wrong?** Measured by AUC (.5 is guessing), 95% bootstrap intervals over pictures.
1. **Planting adds something:** it raises the AUC of (model's own sureness + how bad the view is) by at least .03, interval above 0.
2. Planting alone, without any correct answers, has an AUC with the interval above .5.
3. The share of planted objects found is within .10 of the share of real ones found, at every damage level.

**Decision.** The idea lives if rule 1 holds in both models. If it fails in both, planting is no better than asking the model and measuring blur, and it is dropped. One of two: unclear, and it needs a fresh test.

**Known limits.** The kind and strength of damage are given, not measured. Pasting is crude: a visible rectangle, random place, few examples for some objects. COCO labels sometimes miss objects. Six extra questions per "no".
