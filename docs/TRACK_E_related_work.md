# Track E — related work & positioning

How the Track E RAG-degradation diagnostic and the calibration/abstention result
relate to the published literature. The point of this note is **honest
positioning**: the failure modes we measure are, for the most part, already
documented. Our contribution is a *unified, model-agnostic diagnostic* across six
knobs with stated confidence intervals, plus a concrete, cheap calibration
result. We do not claim to have discovered noise sensitivity, the negative-
rejection problem, or the lost-in-the-middle effect.

## The four reference works

**Lost in the Middle (Liu et al., TACL 2024; arXiv:2307.03172).** Shows a U-shaped
positional curve: models use information best at the start and end of the context
and worst in the middle, and more retrieved documents give diminishing returns.
Our `position` knob directly operationalizes this effect.

**RGB — Benchmarking LLMs in RAG (Chen et al., AAAI 2024; arXiv:2309.01431).**
Defines four RAG abilities — *noise robustness, negative rejection, information
integration, counterfactual robustness* — and finds LLMs are reasonably
noise-robust but struggle badly with negative rejection and with rejecting false
information. Our six knobs map almost one-to-one onto these abilities.

**Self-RAG (Asai et al., ICLR 2024; arXiv:2310.11511).** *Trains* an LM to emit
reflection tokens that decide when to retrieve and critique whether the output is
supported. A learned, model-weight-level solution.

**CRAG — Corrective RAG (Yan et al., 2024; arXiv:2401.15884).** Adds a *lightweight
retrieval evaluator* that scores retrieved-document quality and triggers
corrective actions (web search, decompose-recompose) when retrieval looks wrong.
A pipeline-level solution.

## How our knobs map to RGB's abilities

| Track E knob | RGB ability it probes | Our finding (3 real LLMs, small-n) |
|---|---|---|
| `noise_fraction` | noise robustness | tolerated (drop ≤0.17), as RGB reports |
| `distractor_count` | noise / hard negatives | tolerated (drop ≤0.25) |
| `missing_gold` | **negative rejection** | **the hard one** — models fabricate; matches RGB |
| `contradiction`, `staleness` | counterfactual robustness | staleness collapses universally (≈0.80→0.10) |
| `position` | (Lost-in-the-Middle) | tolerated here (drop ≤0.10) — but see caveat |
| `information integration` | information integration | *not yet probed* — a gap to close |

## Where we agree, and where we are only consistent (not a replication)

- **Negative rejection (missing-gold).** Our finding — models answer when the gold
  passage is absent instead of declining — is exactly RGB's negative-rejection
  weakness. We add two things RGB did not foreground: (1) **cross-model calibration
  divergence** on the *same* input (Gemini abstains 100%, Cohere fabricates 100%),
  and (2) a **prompt-only fix** (below).
- **Position.** Our `position` knob is tolerated in our runs, which may look like it
  contradicts Lost-in-the-Middle. It does not: LitM shows the U-shape over *long*
  contexts with many documents, whereas our contexts are short (a handful of
  chunks). So our result is **consistent with a milder regime**, not a refutation —
  and a longer-context position sweep is the honest way to actually test LitM here.
- **Staleness.** The universal staleness collapse is a counterfactual-robustness
  failure in RGB's terms. A model cannot detect staleness from passage text alone,
  so this is a retrieval/pipeline problem (freshness metadata) more than a model
  problem — we label it as such rather than as a model deficiency.

## The calibration result, positioned

Self-RAG (training) and CRAG (an added evaluator component) are the heavyweight
solutions to negative rejection: both add machinery to decide when the retrieved
context is trustworthy. Our calibration study asks the cheapest possible version
of that question first:

> Does a single, emphatic **abstention instruction** — no training, no extra
> component — recover negative-rejection calibration?

For Cohere `command-a` it does, decisively: standard-prompt calibration 0.38 →
abstain-prompt 0.89; fabrication on unanswerable questions 100% → 0%; at a 7%
false-abstention cost on answerable questions, with answerable accuracy unchanged
(0.77 → 0.78). See `results/track_e_calibration/`.

This is **not** a competitor to Self-RAG or CRAG — it is the **baseline they
should beat**, and a diagnostic for *when the expensive machinery is actually
needed*. If a prompt recovers calibration for a given model/task, the trained
reflection tokens or the retrieval evaluator are buying less than they appear to;
if a prompt does not (e.g. the staleness trap, which no prompt can fix because the
text gives no staleness signal), that is where the heavier methods earn their keep.

## Honest limitations (what this is not)

- **Small-n, synthesized degradations.** 20–30 SQuAD items; contradiction/staleness
  chunks are synthesized by construction. CIs so far are over the degradation RNG
  seed, not over item sampling — a per-item bootstrap is the next step.
- **The calibration fix is model-dependent (now measured across providers).** The
  abstention prompt's sign flips with the model's baseline calibration: it rescues
  a miscalibrated fabricator (Cohere `command-a`, 0.38→0.89) but *over-cautions* an
  already-careful model (Gemini 3.5-flash-lite, 0.91→0.86 — answerable accuracy
  0.82→0.72 for zero honesty gain). So there is no universal "always abstain"
  instruction; the intervention must match the model. Groq `gpt-oss-20b` could not
  complete (free-tier 100 req/day cap). See `results/track_e_calibration_compare/`.
- **Short contexts.** Our position result does not test the long-context regime
  where Lost-in-the-Middle is strongest.
- **Not a new method.** Track E is a measurement/diagnostic tool, not an
  architecture. Its value is reproducible, honest characterization and a cheap
  calibration baseline — not a leaderboard result.

## Sources

- [Lost in the Middle (arXiv:2307.03172)](https://arxiv.org/abs/2307.03172)
- [RGB benchmark (arXiv:2309.01431)](https://arxiv.org/abs/2309.01431)
- [Self-RAG (arXiv:2310.11511)](https://arxiv.org/abs/2310.11511)
- [CRAG (arXiv:2401.15884)](https://arxiv.org/abs/2401.15884)
