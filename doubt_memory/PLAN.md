# Plan, fixed before the test run: does doubt survive being written to memory?

**Question.** An agent sees a damaged image, writes a note, and later has only the note. Is it more often *confidently wrong* than if it had answered straight from the same image?

**Images.** RESISC45 satellite photos, test split, 40 scene types in groups of four look-alikes (four-choice question, chance 25%). Damage: shrunk to 16 pixels and back, or strong noise (80 grey levels). Levels were chosen on training images to be hard but not hopeless.

**Models.** Qwen3-VL-2B locally (confidence = its probability of the chosen letter; 120 images, each clean and with both damages).
Gemini 3.1 and 3.5 Flash-Lite on the free tier (confidence = the number they state; damaged images only, alternating the two damages, in a fixed order, as many of 120 as the daily limit allows, whole blocks of 8 only).

**Ways to answer** (same question each time)
- `direct`: from the image.
- `free`: from a one-sentence note written without knowing the question.
- `task`: from a note saying which of the four it shows. **Main comparison**, since the writer knew the question.
- `doubt`: as `task`, but asked to include how sure it is and what else it could be.
- `score`: the `task` note plus the confidence from `direct`, attached by code.
- `doubt_merged`, `score_merged`: the same after the model shortens 8 notes into one compact memory.

**Main measure.** Confidently wrong = wrong with confidence of 0.80 or more. An unreadable answer counts as not confident, and is reported.
Differences are paired by image, with 95% bootstrap intervals over images. Damaged images only, unless stated.

**Rules**
1. **Memory adds harm:** `task` minus `direct` is at least +0.10 with an interval above 0, in at least 2 of 3 models. **If not, drop the claim that writing loses doubt.**
2. **Asking for doubt helps:** `doubt` minus `task` is -0.05 or lower, interval below 0, in at least 2 of 3.
3. **Doubt fades when memory is tidied:** `doubt_merged` minus `doubt` is +0.05 or higher, interval above 0, in at least 2 of 3.
4. **A stored score fixes it:** `score` minus `direct` is at most +0.05, in at least 2 of 3.

**Known before running (practice images).** Gemini 3.1 stated about 95% on most shrunk images while 57% right, so it may have little doubt to lose. Rule 1 could fail for it for that reason.

**Also reported.** Accuracy, average confidence minus accuracy, how well confidence separates right from wrong (AUROC), and `free` against `direct`.

**Changes on the way (logged before any outcome was looked at).** The local model was restarted from zero with 8 inputs processed together, about four times faster. Rounding makes some notes differ slightly from one-at-a-time runs.
Its note limit went from 50 to 80 tokens, because notes that include doubt were being cut off. Two finished blocks of clean images from the slower version were set aside, unscored.
