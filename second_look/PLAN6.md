# Frozen confirmation on a second image type, fixed before any run

**Method being confirmed (`weighed`).** The agent looks at each picture *without* being shown its note. It stores its probabilities for each look. Looks are added up as log-probabilities, each divided by a temperature that is higher for blurrier pictures. The model never has to decide how far to trust its own note.

**Nothing is tuned on the new images.** The temperatures were fitted on satellite answers only and are stored in [`temps.json`](temps.json) (`temps.py`; Gemma's fair value is the geometric mean of poor and good). The code is `confirm.py` and `analyze_confirm.py`.

**Why weights were added.** In stage 4, adding looks up equally was .09 worse than reading the note after a good first view in InternVL. On that already used satellite data (fitted on half the sites, scored on the other half) weighting by picture quality cut the loss to .04 and raised accuracy after a poor first view in both small models. So the idea was chosen after seeing those data, and only the new images count as evidence.

**Images.** Places365 validation photos, 40 kinds of indoor place in 10 look-alike groups, 4 per kind: 160 places. Same damage levels as before, no turning. Difficulty was checked on 80 *other* photos, no-note answers only (poor / fair / good: Qwen .45 / .64 / .71, InternVL .43 / .63 / .74). Levels were not changed.

**Five looks.** First view poor, fair or good; the other four random and the same in all cases. Notes are the model's own answers.
- `read`: read own note, look, rewrite (usual design). `last`: newest look only. `vote`: most named answer, newest wins ties. `equal`: looks added up without weights. `weighed`: the method.

**One look with a stated reliability** (small models only): as in [`PLAN5.md`](PLAN5.md).

**Models.** Qwen3-VL-2B and InternVL3-2B on all 160; Gemma 4 26B on the first 80, poor and good first views, if the free service allows. No answer: no evidence, no note, quarter credit.

**Rules** (95% bootstrap intervals over places; averaged over first views unless said)
1. `weighed` - `read` at least +.05, interval above 0.
2. No harm after a good first view: lower end of `weighed` - `read` above -.05.
3. `weighed` - `vote` interval above 0.
4. `weighed` - `last` interval above 0.
5. **Stated reliability is ignored:** a note said to be right 25% of the time is still followed over 50% (interval above 50%), and raising that to 95% changes it by less than .10 (upper end). Small models only.

**How it will be reported.** The method is called confirmed for small models only if 1 and 2 hold in both, and general only if they also hold in Gemma. If 3 or 4 fails, the text says that a simpler method does as well. This set is used once; no second try with changed settings.

**Known limits.** Picture quality is given to `weighed`; a real agent would have to measure blur and noise. Four fixed options. Adding log-probabilities and temperature scaling are textbook tools, and looking without reading old notes is [published](https://arxiv.org/abs/2612.26075).
