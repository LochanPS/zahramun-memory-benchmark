# When an AI's own notes blind it: one-page summary

**Question.** An AI agent sees a place badly, writes a wrong note, and comes back for a better look. Does it correct itself?

**Answer.** Often not, if it reads its note first. After a poor first look, small vision models mostly repeat the note. Their later looks held enough information to do 13 to 26 points better. After a good first look, reading the note does little harm.

![Main result](figure1.png)

**What helps depends on the model.**
- **Small models:** look without the note and combine the answers outside the model. This is a known technique; what we add is when it is needed.
- **A larger model (Gemma 4 26B):** save how clear the view was next to the note. That raised accuracy from 54% to 63% after a poor first look. The result is narrow; a repeat on 240 new places is running.

**How it was done.** Three open models, two kinds of picture, 60 to 160 places per test. Pass and fail rules were published before each run. Failed ideas are reported, including our first hypothesis.

**Limits.** Artificial damage, multiple-choice answers, one larger model, no real robot. One no-harm check landed on its limit, so we do not call the method confirmed.

**Next.** Repeat the larger-model result on fresh places, then test it in an agent that chooses where to look.

Draft paper: [`DRAFT.md`](DRAFT.md)
