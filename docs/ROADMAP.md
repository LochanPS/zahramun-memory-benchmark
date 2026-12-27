# Roadmap

Written 26 December 2026, before the first test was scored. Goal: [`PROJECT_GOAL.md`](PROJECT_GOAL.md). Each stage ends with a decision. Rules for each test are written down and pushed before it runs. Failures are reported.

## Stage 1. Does doubt survive being written? (running)
1. Finish the run, score it with the fixed rules, publish the outcome.
2. Read about 40 wrong cases by hand: did the writer drop doubt, was there none to drop, or did the reader ignore it?

| Outcome | What happens next |
|---|---|
| Memory adds confident mistakes in 2 of 3 models | Go to stage 2 as planned |
| Only some models or one kind of damage | Confirm on fresh images first, then study what separates them |
| Notes are no worse, because the model was already overconfident on the image | Drop "writing loses doubt". Shift to *spread*: a wrong first look is saved once and reused many times |
| Notes are no worse, because doubt survives | Drop the claim. Test only longer chains (tidying again and again); if that also fails, choose a new question from `OPEN_PROBLEMS.md` |

**Outcome:** rule 1 failed; moved to what a wrong note does to later looks.

## Stage 2. Does a wrong note spoil later looks? (done)
All four rules passed in both small models. Gemma 4 26B copies notes too but loses little accuracy, so the loss is reported as a small-model result: [`second_look/RESULTS.md`](../second_look/RESULTS.md). The open question is now why models copy or ignore a note instead of weighing it. The planned survey task with many decisions was replaced by this simpler test.

## Stage 3. Does it survive free-text notes? (done for small models)
Yes, all three rules passed in both: [`second_look/RESULTS3.md`](../second_look/RESULTS3.md). Gemma is still to come.

## Stage 4. When does it matter?
Steps 1 and 2 are done: [`second_look/RESULTS4.md`](../second_look/RESULTS4.md). A bad first view does the damage; after a good one, reading the note is as good or better. All three models repeat a wrong note over a correct reading. The two small ones do so even when told it is about another site (Gemma was not tested on that).

The fix is already published with gains under 1 point on ordinary video, so the size of the effect has to be explained.
1. Vary one thing at a time: first view poor or good; later visits to the same place or to different ones.
2. A stronger model on at least 80 sites, including the warning, which may be enough there.
3. A second image type, then one frozen confirmation on fresh images.

4. Done, [`second_look/RESULTS5.md`](../second_look/RESULTS5.md): small models ignore a stated reliability, Gemma uses it well. Weighing outside the model helps only the small ones.
5. Done: frozen confirmation on indoor photos, [`second_look/RESULTS6.md`](../second_look/RESULTS6.md). Large gain after a poor first view in both, but the no-harm rule was missed at the limit in InternVL, so the method is not called confirmed. **Gemma also lost accuracy here after a poor first view (.60 against .75), unlike on satellite pictures**, so the loss is no longer described as a small-model problem only; for Gemma a plain vote does as well.
6. Small models scored, no repair from quality tags ([`second_look/RESULTS7.md`](../second_look/RESULTS7.md)); Gemma to come. The test: a model's own notes with the quality of the view attached, over five looks, on fresh photos. Rules: [`second_look/PLAN7.md`](../second_look/PLAN7.md). This no longer waits for step 5, because it asks a separate question about the stronger model.
   - If it repairs Gemma after a poor first view: the paper offers two fixes, arithmetic for small models and quality tags for stronger ones.
   - If it does not: the accuracy loss is reported as a small-model problem, and no fix for stronger models is claimed.

Step 4 as planned: tell the model how reliable its note is, and compare reading it with weighing it outside the model. Rules: [`second_look/PLAN5.md`](../second_look/PLAN5.md). Added because the stage 4 warning said "Trust what you see now", so a model that ignores its note may only be obeying.

**Stop rule:** if a stronger model shows no effect, or a plain warning removes it, this is reported as a small-model weakness and not as a general finding.

## New question under test
The work above mostly refines known results, so a newer question is being tried: [`NEW_IDEAS.md`](NEW_IDEAS.md), rules in [`self_sealing/PLAN.md`](../self_sealing/PLAN.md). If it survives, it becomes the main question and stages 2 to 4 become its background. If not, idea 2 there is next.

**27 December:** the planted-object idea was tested and dropped ([`planted/RESULTS.md`](../planted/RESULTS.md)). Recommended now: after the self-sealing decision, stop opening new questions and write up stages 2 to 4: when an agent's own notes hurt it, and which fix suits which model.

## Stage 5. Write it up
11. First pass done: [`RELATED_WORK.md`](RELATED_WORK.md). Search once more for new work just before the draft is finished.
12. Four-to-six-page paper draft, figures, and a one-page plain summary for applications.
13. Update the README, site and results manifest to the new project; keep the older study as background.

## Checked after every stage
Is the effect real and large enough to matter? Has someone published it? Is this still the best use of the time before the January 2027 deadlines? Is the simplest rival still beaten?

## Needs the user
Submitting to arXiv or a workshop, and Colab runs if a larger open model is needed. Neither blocks stages 1 to 3.
