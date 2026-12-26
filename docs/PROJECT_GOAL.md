# Project goal

Decided 26 December 2026, **conditional on the first test** ([`doubt_memory/PLAN.md`](../doubt_memory/PLAN.md)). If its rule 1 fails, the claim about writing is dropped and this page is rewritten.

## The question
**When an agent sees something badly and writes it into memory, what happens to its doubt, how far does the mistake spread, and how can it be stopped?**

1. **Loss:** does doubt survive being written down, and being tidied later?
2. **Spread:** how many later conclusions rest on the bad memory?
3. **Repair:** keep the doubt and the source with each memory; look again, ask or abstain when a decision rests on a weak one; recheck what was built on it when it proves wrong.

## Why this one
| Candidate | Verdict |
|---|---|
| Bad perception becoming lasting memory | **Main goal.** Thinnest area found; a survey asks for it (2610.19366); joins vision, memory and agents |
| Fixing conclusions built on a wrong memory | **Part 3, not the headline.** Several 2026 papers already do it for text (2610.05732, 2611.35443, 2605.06527). Starting from a perception error is the different part |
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
