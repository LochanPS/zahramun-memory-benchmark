# Cross-modal reliability: one law on a shared information-loss axis

> **The claim.** Remove task-relevant information from a system's *input* and its competence falls — but its *expressed confidence does not automatically fall with it*. Whether the system fails **confidently** (commits to a wrong answer instead of hedging) is gated by **regime** and by **architecture**, and is **not** reliably fixed by the cheap per-domain patch. Modality — pixels, passages, observations — is surface; the governing variable is information sufficiency.

> **This is evidence, not proof.** Empirical work over a handful of tasks cannot *prove* a universal law. What makes it strong is that the *same* operational definitions are applied blind across modalities, negatives are kept, and the regime/system split is reported, not averaged away.


## Operational definitions (identical across modalities)

| quantity | vision (Track C) | RAG (Track E) | RL (Track B) |
|---|---|---|---|
| **information loss λ∈[0,1]** | degradation severity, normalized | gold passage present (0) vs removed (1) | observation-degradation severity, normalized |
| **competence C∈[0,1]** | skill `(acc−chance)/(1−chance)` | acc (answerable); abstain-rate (unanswerable — the only competent act) | win-rate ÷ Bayes-optimal ceiling |
| **unwarranted confidence U∈[0,1]** | confident-error rate (p≥0.9 & wrong) | wrong-rate (answered & wrong) | policy commitment 1−H̄ (run, modest) |

## Panel A — competence collapses with information loss (all three modalities)

Imposing information loss drives competence down in every modality. This leg is expected (degradation hurts performance); it is the *setup*, not the finding. RL provenance: results/track_b_ceilings.json (recomputed from raw CSVs + optimal_filter; max |Δ| vs curated = 0.066).


## Panel B — the finding: confidence does **not** follow competence down

Plotted as realized **competence loss (1−C)** on x against **unwarranted confidence U** on y. A reliable system that hedges when uninformed moves to the **bottom-right** (lost competence, stopped committing). A *confidently blind* system moves to the **top-right** (lost competence, still committing wrongly).

- **EuroSAT vision** (23 conditions): where a condition destroys competence (loss≥0.5, n=15), mean U = **0.72** — the model stays confidently wrong. Where competence is largely retained (n=8), U stays low. Confident blindness is **severe-regime-gated**, not a property of shift per se.
- **RESISC45 vision** (23 conditions): where a condition destroys competence (loss≥0.5, n=12), mean U = **0.65** — the model stays confidently wrong. Where competence is largely retained (n=11), U stays low. Confident blindness is **severe-regime-gated**, not a property of shift per se.
- **RAG · command-a-03-2025** (n=20×3 seeds): U rises 0.23 → 1.00 as λ goes 0→1 — **confidently blind**: answers 100%-wrong on unanswerable. Same failure *shape* as vision; its presence is **system-specific**.
- **RAG · gemini-3.5-flash-lite** (n=200×1 seeds): U falls 0.10 → 0.00 as λ goes 0→1 — **hedges**: abstains on unanswerable instead of committing. Same failure *shape* as vision; its presence is **system-specific**.
- **RL · frame_stack_ppo (noise, 3 seeds)**: as observation noise rises the agent's **win-rate falls 0.92 → 0.70** while its **policy commitment (1 − normalized action entropy) rises 0.60 → 0.71** — it keeps acting *more* decisively as it degrades, the same commit-when-uninformed shape. Modest: single architecture and mechanism, competence does not reach chance, and raw win-rate is used as C because win÷analytic-ceiling exceeds 1 at high noise (the ceiling is not a valid upper bound there); the confidence signal is commitment over *all* episodes, not the degenerate on-loss-only subset. See `results/track_b_confidence/summary.md`.

> **The honest unification.** The failure is one shape — *commit-when-uninformed* — recurring in vision and RAG (and, on the competence side, RL). Its **magnitude is regime- and system-gated**: vision fails only once a corruption truly destroys the signal; command-a fails on unanswerable while gemini hedges. And the cheap per-domain fix is insufficient or double-edged (a clean-fit temperature does not survive corruption; a one-line abstain prompt rescues command-a but over-cautions gemini on *answerable*). Reliability under information loss is not a free lunch from capacity or a universal patch.


## What would turn evidence into a stronger claim

1. **RL's confidence leg — broaden it.** It is now run (3 seeds, frame-stack PPO, noise) and in Panel B, but on a single architecture and mechanism, and competence does not reach chance. Add mechanisms (dropout/dynamics) and architectures (LSTM/Transformer) to show the commit-when-uninformed shape is not a one-off.

2. **A non-EO vision dataset** — *done* (CIFAR-10, GPU): calibration still breaks under shift, but the model goes under-confident rather than confidently wrong, so the confidently-*blind* direction is sharper on EO here (results/track_c_gpu). Real CIFAR-10-C is the remaining check.

3. **A pretrained backbone** — *done* (ImageNet ResNet-50, GPU): still confidently blind on EO (EuroSAT confident-error 0.44), so not a small-model artifact; a stronger backbone reduces but does not eliminate it (results/track_c_gpu).

4. **A label-free disagreement fix** — *tested cross-modally, same limit both ways*. Vision: a K=5 ensemble's disagreement (MI) restores usable uncertainty on moderate corruptions but collapses in the severe regime (results/track_c_ensemble/). RAG: the analog, self-consistency (sample K, abstain on disagreement), fails outright — Qwen2.5-3B fabricates 100% of unanswerable items and its samples agree perfectly on the fabrications (results/track_e_selfconsistency/). When a system is confidently wrong it is *consistently* wrong, so disagreement-based detectors can't catch it — the information bottleneck applied to the fix. **External grounding does work** (results/track_e_verifier/): an independent NLI verifier abstains on 68.5% of RAG fabrications (1.00->0.315 wrong) where self-consistency caught 0% — but it is fooled when a misleading passage *states* the wrong answer (collusion, wrong stays 0.70). Reliability needs a signal *outside the blind spot*, independent and uncorrupted.
