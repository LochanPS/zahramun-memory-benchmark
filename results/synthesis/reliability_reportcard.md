# Cross-modal reliability report-card (Phase C / C2)

**One thesis, three modalities.** A system's *confidence does not track its correctness once inputs degrade*, and the mitigation is modality- and model-specific, not universal. Each pillar below instantiates the same failure mode with a different task, metric, and fix.

> **Reading contract.** These are three different tasks with non-comparable absolute metrics. The table reports each modality in its own units; the cross-modal figure normalizes to [0,1] *only* to show the shared shape. No single cross-modal number is claimed.

| modality | task | ceiling / floor | reliability signal | failure under degradation | modality-specific mitigation |
|---|---|---|---|---|---|
| **B · RL memory** | static-target POMDP, win-rate | analytic Bayes-optimal filter (~1.00; drift falls to 0.47) | optimality gap (Bayes-optimal ceiling - best learned agent) | best learned agent leaves a gap up to **0.54** below ceiling under masking; at blackout H16 every agent but attention sits ~0.20 vs 1.00 | architecture choice: 16-step attention for retention past the window; extra memory capacit… (architecture, not capacity) |
| **C · Vision** | EuroSAT land-cover, top-1 + ECE | clean acc **0.973** / floor = chance 0.10 | ECE + confident-error rate | accuracy collapses while confidence stays high (*confidently blind*); ECE 0.013→0.911, confident-error → 0.91 | temperature scaling fixes clean ECE (0.013→0.008) but NOT distribution shift |
| **E · RAG** (command-a-03-2025) | SQuAD2 answerable+unanswerable | oracle / closed-book | abstention correctness | standard prompt is confidently wrong on unanswerable (wrong=1.00); abstain-prompt rescues it (abstain=1.00) | one-line abstain instruction — works for this model |
| **E · RAG** (gemini-3.5-flash-lite) | SQuAD2 answerable+unanswerable | oracle / closed-book | abstention correctness | already abstains on unanswerable by default (abstain=1.00); abstain-prompt now over-cautions *answerable* (abstain 0.10, acc 0.82→0.72) | same instruction over-cautions — net harmful here |

## The depth insight that unifies the negative results

Each modality has a *cheap* candidate fix, and in each the cheap fix is insufficient or double-edged:

- **B:** throwing memory capacity at the problem (LSTM) does not buy reliability; only an architecture that can actually use a window (attention) helps, and only on the retention axis.

- **C:** a single temperature fitted on clean data removes in-distribution miscalibration but does **not** survive corruption — overconfidence returns under shift.

- **E:** a one-line abstention instruction rescues a model that was confidently wrong, yet the *same* instruction over-cautions a model that was already calibrated — mitigation is model-specific.


> Takeaway: reliability under degradation is not a free lunch from more capacity or a universal patch; it must be matched to the modality's actual failure mode and verified under shift. That is the throughline across all three pillars.
