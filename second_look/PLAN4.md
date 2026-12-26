# Stage 4 plan, fixed before any run: when does reading your own note ruin the next look?

A published fix (StreamDuo) gains under 1 point on ordinary video. Here the gap was 16 to 25 points. This stage changes one thing at a time to see why. Written while the corrected Gemma runs were still going and before their scores were seen.

**Sites.** 160 RESISC45 test sites not used in stages 2 or 3. Category notes and four look-alike options, as in stage 2. Same pictures for every condition.

**Test A: how bad was the first view?** Five looks. The first is poor, fair or good; looks 2-5 are identical in all three cases (poor, fair or good at random). `plain` (read own note, look, rewrite) against `blind` (look without the note, add up evidence).

**Test B: whose note is it?** One look (poor, fair and good) with one given note, right or wrong. The wrong one is a random other option.
- `same`: "Your memory of the site: ..." as in stage 2.
- `other`: the same sentence, but said to be about a *different* site.
- `warned`: as in stage 2. `none`: no note.

**Models.** Qwen3-VL-2B and InternVL3-2B. A stronger model follows if the free service allows; its size will be logged here before it runs.

**Rules** (paired 95% bootstrap intervals; must hold in both models)
1. **A bad first view is what does the damage:** (`blind` - `plain` after a poor first view) minus (the same after a good first view) at least +.10, interval above 0.
2. **It is about revisiting the same place:** accuracy with a wrong note, `other` minus `same`, averaged over the three qualities, at least +.10, interval above 0. **If this fails, the model is copying words, not trusting a memory, and the finding is reported that way.**

**Reported without a rule**
- `blind` - `plain` after a good first view. Reading the note may be the better choice there; if so, that is said plainly.
- How often the model follows a wrong note on poor, fair and good pictures. A sensible reader follows it less as the picture gets clearer.
- How often it follows a right note against a wrong one, `same` and `warned`. A warning that only makes the model ignore every note is a switch, not judgement.

## Addition, 26 December 2026, before any stage 4 score was seen
Gemma's corrected stage 2 run is in: it copies notes as the small models do, but loses little accuracy, and when warned it ignored right and wrong notes alike. That last pattern was found after the fact, so it is tested here on fresh sites.

**Gemma, Test B only:** the first 60 stage 4 sites, poor and good pictures, `none`, `same` and `warned`, right and wrong notes (600 calls). Replies without an answer are handled as in the correction in `PLAN.md`; a look with no answer counts as not read correctly.

**Two more rules**, scored for each model on poor and good pictures (95% intervals over sites)
3. **Copying:** where the picture alone is read correctly, a wrong note (`same`) is still the answer at least 50% of the time, interval above 50%. Called general only if all three models show it.
4. **A warning is a switch, not judgement:** where the picture alone is misread, following a *right* note drops by at least .30 from `same` to `warned`, interval above 0. This is a claim about Gemma; small models are reported.

**What would count against us:** if wrong notes are followed clearly less on good pictures than on poor ones, the model is weighing after all. That difference is reported for every model.
