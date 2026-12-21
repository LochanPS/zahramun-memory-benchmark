# When systems stay confident as their inputs degrade

**A reliability study across three modalities — RL memory, vision, and
retrieval-augmented QA — with an information-theoretic account of why the cheap
fix fails.**

---

## Abstract

Reliability under distribution shift is studied field-by-field in field-specific
language: optimality gaps in reinforcement learning, calibration and OOD
robustness in vision, hallucination and abstention in LLMs. We hold the lens
fixed and ask one question across all three: **when task-relevant information is
removed from a system's input, does its own expressed confidence fall with its
correctness — and does the obvious per-field remedy restore the coupling?**

Across a partially-observed RL control task measured against an analytic
Bayes-optimal filter, a from-scratch image classifier under corruption, and real
LLMs doing SQuAD2 retrieval QA, we find one recurring shape: **competence
collapses with information loss while expressed confidence does not follow it
down.** The system keeps committing when it can no longer be right. The *shape*
is shared; its *magnitude is gated by regime and by architecture*, and we report
that split rather than averaging it away. In vision, confident blindness is
severe-regime-gated — only once a corruption truly destroys the signal (realized
competence loss ≥ 0.5) does confident-error rise to a mean of 0.72 (EuroSAT) /
0.65 (RESISC45). In RAG it is system-specific — `command-a` goes 100% confidently
wrong on unanswerable questions (U 0.23→1.00) while `gemini-flash-lite` hedges
(U 0.10→0.00). In RL, a frame-stack PPO agent's win-rate falls 0.92→0.70 under
observation noise while its policy commitment *rises* 0.60→0.71 (3 seeds; modest
— one architecture and mechanism).

**The cheap per-domain fix does not reliably restore the coupling.** A single
clean-fit temperature corrects in-distribution calibration (vision ECE
0.013→0.008) but not under shift (gaussian-noise ECE 0.748→0.756); a one-line
abstain prompt rescues `command-a` but over-cautions `gemini` on *answerable*
questions. This is not incidental. Writing degradation as a channel
X→X̃ makes Y→X→X̃ a Markov chain, so the data-processing inequality
caps achievable accuracy, and a top-label-calibrated predictor's confidence is
therefore *forced* to fall as information drains — a system whose confidence
stays high is necessarily miscalibrated (Prop. 1). And one global temperature is
provably insufficient: its best-case residual calibration error is lower-bounded
by the competence-weighted variance of the per-input optimal temperature, which
information loss makes heteroscedastic (Prop. 2). An exact Gaussian-mixture toy
confirms both — confident-error rises 0.006→0.38 as the channel degrades, while
the oracle per-regime temperature sweeps 1.77→15.4 against a global optimum of
1.64, residual ECE tracking the spread at Pearson r = 0.99.

**Contribution.** Not a cross-modal leaderboard — we explicitly decline to
collapse three different tasks into one score. The contribution is (i) one set of
operational definitions (information loss λ, competence C, unwarranted confidence
U) applied *blind* across modalities; (ii) the empirical finding that the
confidence–competence decoupling is a shared shape but regime- and
system-gated; (iii) a proof that the cheapest standard fix cannot close it in
general, numerically confirmed; and (iv) negatives kept throughout. **This is
evidence, not proof** — a handful of tasks cannot establish a universal law — and
what makes it strong is the identical lens, the kept negatives, and the reported
gating.

---

## At a glance

| pillar | task | headline |
|---|---|---|
| **B · RL** | static-target POMDP vs analytic optimum | more memory ≠ better filtering (frame-stack beats LSTM/Transformer; gap to ceiling 0.61 under masking); retention needs a window-using architecture (Transformer-only crossover at H≥8, directionally robust across 5 seeds); confidence rises as competence falls |
| **C · Vision** | EuroSAT / RESISC45 under corruption | confident blindness is severe-regime-gated (U→0.72 / 0.65 once signal is destroyed); temperature scaling fixes clean ECE but not shift ECE; backbone-invariant |
| **E · RAG** | SQuAD2 answerable + unanswerable | decoupling is system-specific — `command-a` confidently blind (U→1.00), `gemini` hedges (U→0.00); abstain-prompt fix is double-edged |
| **Theory** | DPI/Fano + two propositions + exact toy | confident blindness is forced miscalibration (Prop. 1); one global temperature provably cannot fix heteroscedastic info-loss miscalibration (Prop. 2); toy confirms at r = 0.99 |

Narrative synthesis: [`REPORT.md`](REPORT.md) · the law on one axis:
[`../results/synthesis/crossmodal_law.md`](../results/synthesis/crossmodal_law.md)
· theory: [`THEORY.md`](THEORY.md) · limitations:
[`LIMITATIONS.md`](LIMITATIONS.md) · every number → command:
[`RESULTS_MANIFEST.md`](RESULTS_MANIFEST.md). All results regenerate via
[`../reproduce.sh`](../reproduce.sh).
