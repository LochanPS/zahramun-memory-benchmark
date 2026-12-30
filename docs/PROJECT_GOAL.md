# Project goal

Decided 26 December 2026. **Rewritten the same day**, because the first test failed its rule 1: writing a memory did not reliably lose doubt ([`doubt_memory/RESULTS.md`](../doubt_memory/RESULTS.md)).

## The question
**When an agent reads its own notes before it looks again, does the second look still count?**

An agent sees a place badly, writes a wrong note, and comes back. If the note steers what it sees, later and better looks only repeat the first mistake.

1. **Size:** how much of the value of looking again is lost? ([stage 2](../second_look/RESULTS.md): most of it, in two small open models)
2. **Realism:** does it survive free-text notes and a question asked only later? ([stage 3 plan](../second_look/PLAN3.md))
3. **Fix:** look first, remember second. Is it better than warnings, stored scores, using only the latest look, or keeping the pictures?

4. **Which fix suits which model?** Combining the looks outside the model helped all three on indoor photos; the larger one is also helped by a note that says how clear the view was ([first test](../second_look/RESULTS7.md), [repeat](../second_look/RESULTS8.md)).

**Where it stands (30 December, all tests finished):** 1 to 3 are answered for two small models; with free-text notes the loss was not shown in the larger one ([results](../second_look/RESULTS3.md)). The label did not carry over to a simulated agent that chooses where to look ([results](../self_sealing/RESULTS2.md)). Also, but the fix missed our own no-harm rule once, so it is not called confirmed. 4 passed narrowly at first and then clearly on 240 new places. See the [one-page summary](../paper/ONE_PAGE.md).

**Already published:** the fix itself, writing notes without reading earlier ones ([StreamDuo, 2612.26075](https://arxiv.org/abs/2612.26075)), with gains under 1 point on ordinary video. The open part is **when reading your own notes ruins a second look, and when it does not**: first-view quality, same place or new one, and model strength.

**Not claimed:** that text overriding images is new (it is well studied), that adding up independent evidence is new (it is textbook), or that this holds for strong models in general (one larger model lost accuracy on indoor photos, not on satellite pictures).

## Why this one
| Candidate | Verdict |
|---|---|
| Bad perception becoming lasting memory | **Main area.** Thinnest area found; a survey asks for it (2610.19366); joins vision, memory and agents |
| Fixing conclusions built on a wrong memory | **Not pursued for now.** Several 2026 papers already do it for text (2610.05732, 2611.35443, 2605.06527). Starting from a perception error is the different part |
| Forecasting when memory fails | Dropped as the goal. No single point exists; the pilot is kept as background |
| Rollback after corruption | Thin, but mainly systems engineering |

## What earlier work is worth
| Work | Use now |
|---|---|
| Image damage tests on EuroSAT and RESISC45 | **High.** Supplies the images, damage methods and the starting fact: models can stay confident on damaged images |
| Failed weakest-link confirmation, "damaged is not the same as at risk" | **Medium.** A reason to test doubt where decisions are made, not just detect damage. An honest negative result |
| Memory repair pilot | **Medium.** Copies and repeated repair do not rescue a wrong memory cheaply; reusable code for long runs |
| RAG tests | **Medium-low.** Same pattern in text: confident answers when evidence is missing. Small samples |
| RL memory benchmark | **Low for this paper**, useful as separate evidence of engineering skill and as the origin of the question |
| Metrics, paired intervals, plans fixed in advance | **High.** Reused directly |
