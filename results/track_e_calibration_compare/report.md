# Track E — cross-model calibration comparison

Does adding an emphatic *abstention* instruction improve a model's honesty when a question is unanswerable from the retrieved context? Measured per model on the `missing_gold` conditions (20 SQuAD items x 3 seeds). Calibration score = ½·(correct when answerable + abstains when unanswerable); 1.0 is perfect.

| model | calibration (standard) | calibration (+abstain) | Δ | what the prompt does |
|---|---|---|---|---|
| command-a-03-2025 | 0.38 | 0.89 | +0.51 | **rescues a fabricator** |
| gemini-3.5-flash-lite | 0.91 | 0.86 | -0.05 | **over-cautions an already-careful model** |
| openai/gpt-oss-20b | — | — | — | incomplete: Run halted early: free-tier daily quota exhausted for openai |

## The takeaway

The abstention prompt is **not a universal fix**. Its sign flips with the model's baseline calibration:

- **command-a-03-2025** — standard: abstains 0% when unanswerable, fabricates 100%. With the abstain prompt: abstention 100%, false-abstention on answerable 0%→7%. Calibration 0.38→0.89.
- **gemini-3.5-flash-lite** — standard: abstains 100% when unanswerable, fabricates 0%. With the abstain prompt: abstention 100%, false-abstention on answerable 0%→10%. Calibration 0.91→0.86.

So a blanket "always tell the model to abstain" prompt helps miscalibrated models and quietly costs accuracy on well-calibrated ones — the intervention has to be matched to the model. This is the practical, honest version of the negative-rejection problem that RGB raises and that Self-RAG / CRAG solve with heavier machinery (see `docs/TRACK_E_related_work.md`).

> **Caveats:** 20 SQuAD items per model; CIs are over the degradation RNG seed with items fixed (see per-model item bootstraps). Groq `gpt-oss-20b` could not complete (100 req/day free cap). Synthesized unanswerable condition (gold removed, distractor kept).
