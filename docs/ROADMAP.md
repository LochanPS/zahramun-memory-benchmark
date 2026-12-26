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

## Stage 2. How far does one wrong memory spread?
3. Build a small survey task with exact answers: sites are seen once (some damaged), written to memory, then used for several later decisions (routes, counts, priorities).
4. Compare the same images answered directly, from notes, and from notes tidied 1, 3 and 5 times.
5. Measure wrong decisions caused per bad memory, and how many remain after the bad memory is corrected.
   **Stop rule:** if a bad memory causes no more wrong decisions than the same bad image used directly, spread is not a contribution.

## Stage 3. The fix
6. **Doubt-keeping memory:** each entry stores the claim, how well it was seen, the alternatives, and links to its source and to what was built on it. When a decision rests on a weak entry: look again, ask or abstain. When an entry proves wrong: recheck what depends on it.
7. Rivals at equal cost: plain notes, "write your doubt" prompt, stored score alone, keep every image, look again at random, look again at everything.
8. Remove one part at a time to see which matters. **Success:** fewer wrong decisions than every rival at the same number of extra looks, on unseen images.

## Stage 4. Does it hold elsewhere?
9. Repeat the main result on a second image type (everyday photos) and at least one stronger model.
10. One confirmation run on fresh images with everything frozen.

## Stage 5. Write it up
11. Read the closest papers in full (2606.08277, 2607.15657, 2610.19366, 2605.14906, 2610.05732) and search again for new work.
12. Four-to-six-page paper draft, figures, and a one-page plain summary for applications.
13. Update the README, site and results manifest to the new project; keep the older study as background.

## Checked after every stage
Is the effect real and large enough to matter? Has someone published it? Is this still the best use of the time before the January 2027 deadlines? Is the simplest rival still beaten?

## Needs the user
Submitting to arXiv or a workshop, and Colab runs if a larger open model is needed. Neither blocks stages 1 to 3.
