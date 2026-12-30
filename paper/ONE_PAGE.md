# When an AI's own notes blind it: one-page summary

**Question.** An AI agent sees a place badly, writes a wrong note, and comes back for a better look. Does it correct itself?

**Answer.** Often not, if it reads its note first. After a poor first look, small vision models mostly repeat the note. Their later looks held enough information to do 13 to 26 points better. After a good first look, reading the note does little harm.

![Main result](figure1.png)

**What helps.**
- **All three models, on indoor photos:** look without the note and combine the answers outside the model. This is a known technique; what we add is when it is needed.
- **Only the larger model (Gemma 4 26B):** save how clear the view was next to the note. That raised accuracy from 54% to 63% in a first test and from 53% to 65% on 240 new places. A sentence that says nothing about quality gave only 55%.

**How it was done.** Three open models, two kinds of picture, 60 to 240 places per test. Pass and fail rules were published before each run. Failed ideas are reported, including our first hypothesis.

**Limits.** With free-text notes on satellite pictures, the loss appeared in the two small models but was not shown in the larger one. Artificial damage, multiple-choice answers, one larger model, no real robot. One no-harm check landed on its limit, so we do not call the method confirmed.

**Where the label did not work.** In a simulated search task where the agent chooses where to look, the label missed its rule in the deciding model. A plain list of every look did better. Lesson: do not let one rewritten note replace the separate looks.

Draft paper: [`DRAFT.md`](DRAFT.md)
