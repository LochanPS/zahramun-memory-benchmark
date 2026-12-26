# Stage 3 plan, fixed before the test run: free notes, question asked only at the end

Stage 2 used one-category notes and a question known in advance. Real agents write free notes and are asked later. Does the effect survive that?

**Setup.** 160 fresh RESISC45 test sites, none used in stage 2. Five looks, damaged as in stage 2. Notes of up to 40 words. The four-choice question comes only at the end, from notes alone.

**Methods**
- `running`: read the note, look, rewrite it. **The usual design.**
- `careful`: the same, told the note may come from a poor view and to correct it when the new picture disagrees.
- `separate`: write each note without seeing the earlier ones, keep all five. **The fix.** Same number of looks and writing calls as `running`, but stores five notes.
- `merged`: like `separate`, but text-only calls fold the notes into one. Same storage as `running`, four more calls.
- `last`: only the newest separate note. `first`: only the first. `images`: all five pictures.

**Models.** Qwen3-VL-2B and InternVL3-2B, 160 sites each. Gemma 4 26B on as many as the free service allows, reported separately.

**Rules** (paired 95% bootstrap intervals; must hold in both small models)
1. **The effect survives free notes:** `separate` - `running` at least +.05, interval above 0. **If not, the finding is limited to category notes and is reported that way.**
2. **Asking for care is not enough:** `separate` - `careful` at least +.03, interval above 0.
3. **Memory is worth having:** `separate` - `last`, interval above 0. Stage 2 could not show this.

The effect is called general only if Gemma also shows rule 1. `merged` and `images` are reported without a rule.

**Added 26 December, before any Gemma stage 3 reply:** Gemma runs on 80 sites, the first 80 of the same 160. Replies without an answer are handled as in the correction in `PLAN.md`.
