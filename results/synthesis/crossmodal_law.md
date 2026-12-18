# Cross-modal reliability: one law on a shared information-loss axis

> **The claim.** Remove task-relevant information from a system's *input* and its competence falls — but its *expressed confidence does not automatically fall with it*. Whether the system fails **confidently** (commits to a wrong answer instead of hedging) is gated by **regime** and by **architecture**, and is **not** reliably fixed by the cheap per-domain patch. Modality — pixels, passages, observations — is surface; the governing variable is information sufficiency.

> **This is evidence, not proof.** Empirical work over a handful of tasks cannot *prove* a universal law. What makes it strong is that the *same* operational definitions are applied blind across modalities, negatives are kept, and the regime/system split is reported, not averaged away.


## Operational definitions (identical across modalities)

| quantity | vision (Track C) | RAG (Track E) | RL (Track B) |
|---|---|---|---|
| **information loss λ∈[0,1]** | degradation severity, normalized | gold passage present (0) vs removed (1) | observation-degradation severity, normalized |
| **competence C∈[0,1]** | skill `(acc−chance)/(1−chance)` | acc (answerable); abstain-rate (unanswerable — the only competent act) | win-rate ÷ Bayes-optimal ceiling |
| **unwarranted confidence U∈[0,1]** | confident-error rate (p≥0.9 & wrong) | wrong-rate (answered & wrong) | *no native readout — omitted* |

## Panel A — competence collapses with information loss (all three modalities)

Imposing information loss drives competence down in every modality. This leg is expected (degradation hurts performance); it is the *setup*, not the finding. RL provenance: results/track_b_ceilings.json (recomputed from raw CSVs + optimal_filter; max |Δ| vs curated = 0.066).


## Panel B — the finding: confidence does **not** follow competence down

Plotted as realized **competence loss (1−C)** on x against **unwarranted confidence U** on y. A reliable system that hedges when uninformed moves to the **bottom-right** (lost competence, stopped committing). A *confidently blind* system moves to the **top-right** (lost competence, still committing wrongly).

- **EuroSAT vision** (23 conditions): where a condition destroys competence (loss≥0.5, n=15), mean U = **0.72** — the model stays confidently wrong. Where competence is largely retained (n=8), U stays low. Confident blindness is **severe-regime-gated**, not a property of shift per se.
- **RESISC45 vision** (23 conditions): where a condition destroys competence (loss≥0.5, n=12), mean U = **0.65** — the model stays confidently wrong. Where competence is largely retained (n=11), U stays low. Confident blindness is **severe-regime-gated**, not a property of shift per se.
- **RAG · command-a-03-2025** (n=20×3 seeds): U rises 0.23 → 1.00 as λ goes 0→1 — **confidently blind**: answers 100%-wrong on unanswerable. Same failure *shape* as vision; its presence is **system-specific**.
- **RAG · gemini-3.5-flash-lite** (n=200×1 seeds): U falls 0.10 → 0.00 as λ goes 0→1 — **hedges**: abstains on unanswerable instead of committing. Same failure *shape* as vision; its presence is **system-specific**.
- **RL**: no decoupling point yet — the policy-entropy readout (`scripts/rl_confidence.py`) is committed ready-to-run but needs torch/stable-baselines3 and a trained checkpoint (see docs/LIMITATIONS.md §3).

> **The honest unification.** The failure is one shape — *commit-when-uninformed* — recurring in vision and RAG (and, on the competence side, RL). Its **magnitude is regime- and system-gated**: vision fails only once a corruption truly destroys the signal; command-a fails on unanswerable while gemini hedges. And the cheap per-domain fix is insufficient or double-edged (a clean-fit temperature does not survive corruption; a one-line abstain prompt rescues command-a but over-cautions gemini on *answerable*). Reliability under information loss is not a free lunch from capacity or a universal patch.


## What would turn evidence into a stronger claim

1. **RL's confidence leg.** Harness committed (`scripts/rl_confidence.py`): logs policy action-distribution entropy as U so RL enters Panel B, not just Panel A. Needs torch/stable-baselines3 + a trained checkpoint to run (see docs/LIMITATIONS.md §3).

2. **A non-EO vision dataset** (CIFAR-10-C) to show the severe-regime gating holds outside Earth observation.

3. **A pretrained backbone** (GPU) to rule out a small-from-scratch-model artifact.

4. **A label-free detector** that fires exactly in the high-U region — the instrument that would let one *predict* the confidently-blind regime without labels.
