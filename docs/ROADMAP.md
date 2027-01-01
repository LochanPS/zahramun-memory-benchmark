# Roadmap

Written 26 December 2026, before the first test was scored. Goal: [`PROJECT_GOAL.md`](PROJECT_GOAL.md). Each stage ends with a decision. Rules for each test are written down and pushed before it runs. Failures are reported.

## Stage 1. Does doubt survive being written? (done, failed its rule)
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

## Stage 3. Does it survive free-text notes? (done)
In the small models yes, all three rules passed in both; in Gemma the effect is not shown (80 sites, +.02, -.10 to .14): [`second_look/RESULTS3.md`](../second_look/RESULTS3.md).

## Stage 4. When does it matter?
Steps 1 and 2 are done: [`second_look/RESULTS4.md`](../second_look/RESULTS4.md). A bad first view does the damage; after a good one, reading the note is as good or better. All three models repeat a wrong note over a correct reading. The two small ones do so even when told it is about another site (Gemma was not tested on that).

The fix is already published with gains under 1 point on ordinary video, so the size of the effect has to be explained.
1. Vary one thing at a time: first view poor or good; later visits to the same place or to different ones.
2. A stronger model on at least 80 sites, including the warning, which may be enough there.
3. A second image type, then one frozen confirmation on fresh images.

4. Done, [`second_look/RESULTS5.md`](../second_look/RESULTS5.md): small models ignore a stated reliability, Gemma uses it well. Weighing outside the model helps only the small ones.
5. Done: frozen confirmation on indoor photos, [`second_look/RESULTS6.md`](../second_look/RESULTS6.md). Large gain after a poor first view in both, but the no-harm rule was missed at the limit in InternVL, so the method is not called confirmed. **Gemma also lost accuracy here after a poor first view (.60 against .75), unlike on satellite pictures**, so the loss is no longer described as a small-model problem only; for Gemma a plain vote does as well.
6. Done, [`second_look/RESULTS7.md`](../second_look/RESULTS7.md): storing how good the view was with the model's own note helps Gemma after a poor first view (+.085, .002 to .173) and does nothing for the small models. By the rules fixed in advance this is a pass, but a fragile one; it needs a repeat on more places.
7. The repeat of step 6 on 240 fresh places is done, [`RESULTS8.md`](../second_look/RESULTS8.md): the label helps Gemma by +.121 (.071 to .175), and what it says matters. Gemma's free-text notes are scored too (stage 3). Runs restart by themselves after each daily reset.

Step 4 as planned: tell the model how reliable its note is, and compare reading it with weighing it outside the model. Rules: [`second_look/PLAN5.md`](../second_look/PLAN5.md). Added because the stage 4 warning said "Trust what you see now", so a model that ignores its note may only be obeying.

**Stop rule:** if a stronger model shows no effect, or a plain warning removes it, this is reported as a small-model weakness and not as a general finding.

## New question under test
The work above mostly refines known results, so a newer question is being tried: [`NEW_IDEAS.md`](NEW_IDEAS.md), rules in [`self_sealing/PLAN.md`](../self_sealing/PLAN.md). If it survives, it becomes the main question and stages 2 to 4 become its background. If not, idea 2 there is next.

**28 December: self-sealing notes decided** ([`RESULTS.md`](../self_sealing/RESULTS.md)). It passed its keep-alive rule by the letter, but wrong notes did not survive more than under a sensible rule, so it does not become the main question. Its useful part joins the main study: agents that choose where to look did much better when notes kept more than a verdict. [`PLAN2.md`](../self_sealing/PLAN2.md) tests whether one word about the view is enough.

**27 December:** the planted-object idea was tested and dropped ([`planted/RESULTS.md`](../planted/RESULTS.md)). Decided now that self-sealing is scored: stop opening new questions and write up stages 2 to 4: when an agent's own notes hurt it, and which fix suits which model.

## Stage 5. Write it up
11. First pass done: [`RELATED_WORK.md`](RELATED_WORK.md). Search once more for new work just before the draft is finished.
12. Started: the arXiv version in [`paper/arxiv`](../paper/arxiv), [`paper/DRAFT.md`](../paper/DRAFT.md) and [`paper/ONE_PAGE.md`](../paper/ONE_PAGE.md).
13. Done 27 December: README, site, results manifest and application summary lead with the new project; the older study is kept as background.

## Closing this project (decided 28 December 2026)
No new questions are opened here. In order:
**30 December: steps 1 to 4 are done.** The affiliation was added on 1 January 2027. Left: the author reads and submits.
1. Finish the running tests: Gemma's repeat (done), Gemini's view-quality follow-up (done, [`RESULTS2`](../self_sealing/RESULTS2.md): the label missed its rule, a list of looks did better), Gemma's free-text notes (done). Score each once by its fixed rules.
2. Fill the marked places in [`paper/arxiv/main.tex`](../paper/arxiv/main.tex), and change the title, abstract or conclusion if the results ask for it.
3. Search once more for new papers. Update related work, draft, one-page summary, README, site and manifest to the final numbers.
4. Check every number in the paper against the result files, then build the upload file ([`paper/UPLOAD.md`](../paper/UPLOAD.md)).
5. The author reads, edits and uploads it. After that, a new research problem.

## Checked after every stage
Is the effect real and large enough to matter? Has someone published it? Is this still the best use of the time before the January 2027 deadlines? Is the simplest rival still beaten?

## Needs the user
Submitting to arXiv or a workshop, and Colab runs if a larger open model is needed. Neither blocks stages 1 to 3.
