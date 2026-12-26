# Stage 1 results: does doubt survive being written to memory?

Rules were fixed first in [`PLAN.md`](PLAN.md). Damaged satellite images. Qwen3-VL-2B: 120 images, each with two kinds of damage. Gemini 3.1 and 3.5 Flash-Lite: 40 and 32 images, where the free daily limit ended the run.

**Verdict: the headline claim fails and is dropped.** Memory added confident mistakes in only 1 of 3 models; the rule needed 2.

| Rule | Qwen3-VL-2B | Gemini 3.1 | Gemini 3.5 | Outcome |
|---|---|---|---|---|
| 1. Plain note against image: confidently wrong | **+0.48** (0.39 to 0.57) | -0.10 (-0.23 to 0.00) | +0.06 (-0.06 to 0.19) | **Fail** |
| 2. Asking for doubt against plain note | -0.13 (-0.19 to -0.06) | -0.13 (-0.28 to 0.03) | -0.28 (-0.44 to -0.13) | Pass |
| 3. Doubt fades when memory is tidied | +0.03 (-0.01 to 0.08) | -0.10 (-0.23 to 0.00) | +0.06 (-0.09 to 0.22) | **Fail** |
| 4. Stored score, against image | **+0.48** | -0.13 | 0.00 | Pass, but see below |

## What it means
- **Plain notes carry no doubt.** Only 1 of the 312 plain notes on damaged images held a doubt word, and readers gave them about 100% confidence, in all three models. *(Doubt words counted afterwards.)* The prompt asked which option it was, which invites a flat statement; free notes did hedge 31-75% of the time, mostly about blur.
- **Why rule 1 still failed:** the Gemini models already claimed 84-87% confidence on the image while 58-66% right. There was little stated doubt left to lose.
- **The comparison is not like for like.** Qwen's confidence is its internal probability; Gemini's is a number it states. Part of the difference between models may be that.
- **Rule 4 passes on paper only.** It holds where the score was already overconfident. Qwen ignored the attached score completely.
- **Asking twice is not a fix.** Whether repeated looks agree separated right from wrong notes weakly at best. *(Explored afterwards.)*

## Limits
Small Gemini samples; one image type; four-choice questions; one small open model.

## Decision
Per [`ROADMAP.md`](../docs/ROADMAP.md): drop "writing loses doubt" as the headline and move to **spread**: what a wrong saved note does to later perception.
