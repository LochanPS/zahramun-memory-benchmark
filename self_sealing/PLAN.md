# Pilot: which wrong notes survive? Rules fixed before any model run

Built to kill the idea in [`PROPOSAL.md`](PROPOSAL.md) cheaply if it is wrong.

**World** (`pilot.py`, simulated, text only). 12 rooms, about a third with a medicine shelf that refills every night. One quick walk-through, then 8 days with exactly 4 rooms searched a day. Half of all views are unclear. Unclear views miss medicine 60% of the time, clear ones 10%. Every note is true to what the camera reported, and the full log is kept, so copying old notes plays no part. The model only decides where to look.

**Ways of keeping notes**
- `free`: every look with its day and view quality. - `told`: the same plus the miss rates. - `verdict`: only "medicine here" or "no medicine here", as many memory systems store it.

**Compared with fixed rules on the same worlds:** `targeted` (rooms most likely to hold medicine, by Bayes' rule), `random` (rooms noted as having it, then any).

**Models.** Gemma 4 31B, all 8 days, 40 worlds. For day 1 only, up to 45 worlds: gpt-oss-120b, gpt-oss-20b and Qwen 3.8 27B (free limit of 100 calls a day each).

**Reading the outcome** (Gemma 4 31B, 95% bootstrap intervals over worlds)
1. **The idea as a weakness of strong models is dead** if `free` collects at least 95% as much as `targeted`, or the interval of the difference includes 0. Then a model given the view quality already rechecks sensibly.
2. **It lives** if `free` collects less than 95% of `targeted`, interval below 0, and its best-spare-choice share is below 80%.
3. `free` minus `verdict` above 0 (interval) means that throwing away view quality costs something. True almost by design for a sensible reader, so it is a practical point and not a discovery.
4. In between: called unclear.

**Known limits.** A made-up world with rates we chose. "Best spare choice" counts visits to "no" rooms that were at least as likely as every "no" room left out. Exploring by language models in bandit tasks is well studied ([2403.15371](https://arxiv.org/abs/2403.15371)): they often never return to the best option. A pass here would have to show something beyond that.

## Change made 27 December 2026, before any result was looked at
Gemma 4 31B returns "high demand" errors on the free service. **Gemini 3.5 Flash-Lite takes its place as the model that decides**, with the same worlds, rules and limits. Gemma 4 31B will be added if it becomes available. Worlds are run in order, so if the daily limit stops the run, only worlds finished in all three ways are scored.

**Also before any result was looked at:** Gemini 3.5 Flash-Lite hit its free limit (500 calls a day) after 9 answers and continues after 08:00 UTC. Gemini 3.1 Flash-Lite is run meanwhile as an extra model, up to its own limit (about 20 worlds). It is reported by the same rules but does not decide.

## First-day results of the extra models (27 December 2026; they do not decide)
gpt-oss-120b sent 57 of 58 spare visits to rooms seen only unclearly (random would give 33), without being told the miss rates. gpt-oss-20b did so 21 of 21 times when its reply was readable (18 of 36 replies were not). Qwen 3.8 27B stopped after 4 worlds. **So with view quality in the notes, these models recheck sensibly, and the idea looks close to dead as a weakness of the model.** What matters is that the note says how good the view was.
