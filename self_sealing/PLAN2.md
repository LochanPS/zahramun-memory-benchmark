# Is it the view quality? Rules fixed before any run

**Question.** In [`RESULTS.md`](RESULTS.md), an agent that chooses where to look did much better with full notes than with bare verdicts. Full notes differ in two ways: they say how clear each view was, and they list every look. Is it enough to add the view quality to the bare verdict? This is the labelled-note fix of [`second_look/PLAN8.md`](../second_look/PLAN8.md), tested where the agent decides for itself where to look.

**World.** Same as [`PLAN.md`](PLAN.md), but 40 new worlds (numbers 40 to 79) that no model has seen.

**Ways of keeping notes**
- `verdict`: "no medicine here", as before.
- `tagged`: "no medicine here (from an unclear view)". The same single verdict plus the clearest view among the looks that support it.
- `log`: every look with its day, without the view quality.

**Models.** Gemini 3.5 Flash-Lite decides. Gemini 3.1 Flash-Lite is run the same way and must point in the same direction for the result to be called general.

**Rules** (medicine found per day, 95% bootstrap intervals over worlds, scored once when all 40 worlds are complete)
1. `tagged` - `verdict` is at least +.10, interval above 0: one word about the view is worth storing.
2. `tagged` - `log` has its interval above 0: the view quality is worth more than the full history without it. If the interval includes 0, we say only that both help or not, by their own comparison with `verdict`.
3. Reported, not deciding: `log` - `verdict`, and the share of the `targeted` rule each one reaches.

**What each outcome means**
- 1 holds: the paper can say the fix also works when the agent chooses where to look, in this simulated world.
- 1 fails: the gain in the first test came from the history, and the paper does not claim the fix for such agents.

**Known limits.** Text-only simulated world with rates we chose. View quality is given and always true. A sensible reader should gain from the label, so a pass shows that these models use it, not that a new principle was found.
