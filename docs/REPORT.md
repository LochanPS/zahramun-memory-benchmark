# When systems stay confident as their inputs degrade

**A reliability study across three modalities: RL memory, vision, and retrieval-augmented QA.**

> One thesis. A learning system's *confidence does not track its correctness
> once inputs degrade*, and the cheap candidate fix is, in every modality,
> either insufficient or double-edged. We show this with three deliberately
> different tasks — a partially-observed RL control problem measured against an
> analytic optimum, a from-scratch image classifier under corruption, and real
> LLMs doing retrieval-augmented QA — and resist collapsing them into a single
> score. The value is the *shared shape* and the *modality-specific* nature of
> the mitigation, not a cross-modal leaderboard.

A one-page consolidated abstract is in [`docs/ABSTRACT.md`](ABSTRACT.md).

This document is the narrative synthesis. Every number traces to a committed
artifact via [`docs/RESULTS_MANIFEST.md`](RESULTS_MANIFEST.md); every result
regenerates via [`reproduce.sh`](../reproduce.sh). The information-theoretic basis
is §7 ([`docs/THEORY.md`](THEORY.md)); related work and positioning are in §8; statistical
power and limitations are stated explicitly in §5 and §9 ([`docs/LIMITATIONS.md`](LIMITATIONS.md)),
not buried.

---

## 1. The question

"Reliability under distribution shift" is studied per-field with per-field
vocabulary: optimality gaps in RL, calibration/OOD-robustness in vision,
hallucination/abstention in LLMs. We ask whether a single failure shape recurs
across all three when you hold the lens fixed — *does the system's own
confidence remain high while its correctness falls?* — and whether the obvious
remedy in each field actually restores reliability under shift.

We instantiate three pillars, each with a *ceiling* (what perfect behaviour
would look like) and a *reliability signal* (a measurable gap between confidence
and correctness):

| pillar | task | ceiling | reliability signal |
|---|---|---|---|
| **B** | static-target POMDP (BeaconTrackingEnv) | analytic Bayes-optimal filter | optimality gap (ceiling − agent win-rate) |
| **C** | EuroSAT land-cover classification | clean accuracy / chance floor | ECE + confident-error rate |
| **E** | SQuAD2 answerable + unanswerable QA | oracle context / correct abstention | abstention correctness |

---

## 2. Pillar B — memory architecture under degradation (RL)

**Setup.** A static target must be localised from the agent's exact position plus
a *degraded* beacon estimate. Four agents span a memory axis: **MLP** (no
memory), **frame-stack k=4** (bounded window), **LSTM** (recurrence), and a
**Transformer** over a 16-step window (bounded attention). Fair budgets: MLP /
frame-stack 150k steps, LSTM / Transformer 400k. The ceiling is the matched
Bayes-optimal filter (Kalman; particle filter for drift). Two axes: **filtering**
(signal corrupted but present every step) and **retention** (reading withheld for
a contiguous blackout of H steps).

**Result 1 — more memory does not help filtering.** The bounded-window
frame-stack is the best *learned* agent at essentially every corrupted level of
every filtering mechanism. Neither recurrence nor attention beats it; both land
in the LSTM range. Under noise intensity 4, the best agent reaches 0.75 against a
ceiling of 0.93; under masking 0.85, 0.39 against a ceiling of 1.00 — a gap of
**0.61**. So "extra memory doesn't help" is *not* an LSTM-trainability artifact:
two independent long-memory architectures underperform a 4-frame window when the
signal is always available.

**Result 2 — the retention crossover.** When the reading is withheld for H steps,
the ceiling is trivially 1.00 (remember one number). Within the frame-stack's
window (H≤4) it is best; **beyond it (H≥8) the 16-step Transformer is the only
architecture that retains**:

| horizon H | MLP | stack4 | LSTM | Transformer | optimal |
|---|---|---|---|---|---|
| 8 | 0.18 | 0.37 | 0.31 [0.02, 0.60] | **0.52 [0.37, 0.67]** | 1.00 |
| 16 | 0.18 | 0.22 | 0.21 [0.11, 0.31] | **0.45 [0.22, 0.68]** | 1.00 |

**Honest reading.** The direction is consistent across all 5 seeds (Transformer ≥
LSTM at every H≥8), but single-horizon 95% CIs overlap, so we report the
crossover as **directionally robust, not a clean significant separation at one
horizon** (the LSTM's wide H=8 interval is driven by one high-variance seed). The
LSTM — with unbounded capacity in principle — never exceeds the memoryless MLP at
long H under PPO. **Capacity ≠ usable memory**: the Transformer, on the same
budget, does learn the latch. The reliability takeaway: throwing memory *capacity*
at the problem does not buy reliability; only an architecture that can be trained
to use a window does, and only on the axis (retention) that actually needs it.
This architecture ordering is **task-specific and may not transfer** — POPGym
(arXiv 2303.01859) finds older RNNs often *surpass* linear transformers and newer memory models on its RL suite, the
opposite ordering — so we treat the RL leg as a *qualitative parallel* to the
confidence–competence story, not a general memory-architecture claim (§8, §9).

---

## 3. Pillar C — confidently blind vision (EuroSAT)

**Setup.** A small **from-scratch ResNet** (no pretrained weights — the usual
download host is blocked in this environment, which also keeps the study honestly
"small-model") classifies Sentinel-2 RGB land-cover into 10 classes, trained with
geometric augmentation only (flips / 90° rotations — *not* the degradation axes,
so training stays clean). We evaluate on four synthetic degradation axes (cloud
occlusion, resolution, band dropout, noise), on seven standard **EuroSAT-C** real
corruptions, and with **temperature scaling** fitted on a held-out clean split.
3 seeds; 2,700-image test set.

**Result — accuracy collapses while confidence does not.** Clean accuracy is
**0.973 ± 0.003**. Under degradation the model stays confident as it fails:

| condition | accuracy | ECE | confident-error rate (≥0.9) |
|---|---|---|---|
| clean | 0.973 | 0.013 | 0.003 |
| EuroSAT-C mean (7 real corruptions) | 0.410 | — | — |
| gaussian_noise (EuroSAT-C) | 0.183 | 0.748 | 0.810 |
| synthetic noise (worst) | 0.086 | 0.911 | 0.913 |

At the worst synthetic severity the model is wrong on ~91% of inputs while
assigning ≥0.9 confidence to ~91% of them — **confidently blind**. Crucially this
is **backbone-invariant**: the same pattern appeared with the first-pass 1-block
CNN (clean ~0.75), so it is a property of the task+degradation, not of a toy
model. (The worst-case ECE/conf-err are computed from the data, not asserted.)

**The cheap fix fails under shift.** Temperature scaling (T = 0.90) does fix
*in-distribution* calibration: clean ECE 0.013 → 0.008. But a single clean-fit
temperature does **not** survive distribution shift — on `gaussian_noise`,
ECE 0.748 → **0.756** (no improvement; marginally worse). This negative result is
kept, and is the vision analog of Pillar E's model-dependent mitigation.

**Per-class.** Under cloud=0.25, `Residential` and `Forest` collapse hardest
(accuracy drops 0.95 and 0.88), while `Industrial` and `SeaLake` stay robust —
degradation is not uniform across land covers.

**GPU replication — pretrained backbone + a non-EO dataset.** To answer "maybe it's a
small-from-scratch-model artifact" and "maybe it's EO-only," the identical pipeline was
run on a free GPU with an **ImageNet-pretrained ResNet-50** across EuroSAT, RESISC45
and **CIFAR-10** (natural images), 3 seeds ([`results/track_c_gpu/summary.md`](../results/track_c_gpu/summary.md)):

| dataset | backbone | clean acc | peak confident-error under degradation |
|---|---|---|---|
| EuroSAT | ResNet-50 (pretrained) | 0.975 | **0.44** |
| RESISC45 | ResNet-50 (pretrained) | 0.863 | 0.17 |
| CIFAR-10 (non-EO) | ResNet-50 (pretrained) | 0.932 | 0.09 |

Two honest conclusions: (1) **the small-model objection is answered** — a strong,
well-calibrated pretrained ResNet-50 is *still* confidently blind on EO imagery under
severe corruption (confident-error 0.44 on EuroSAT; temperature scaling still fails),
though it is **less** so than the from-scratch model (EuroSAT 0.90 → 0.44), i.e. a
better backbone *reduces but does not eliminate* the failure. (2) **An honest
refinement on generality:** on non-EO CIFAR-10 calibration still breaks under shift
(ECE up to ~0.46), but the model becomes **under-confident** rather than confidently
wrong (confident-error ~0.09) — so the dangerous confidently-*wrong* direction is, in
this setup, sharper on Earth observation than on natural images. We report that split
rather than flatten it into "reproduces everywhere."

---

## 4. Pillar E — abstention under unanswerable retrieval (RAG)

**Setup.** Real LLMs answer SQuAD2 items in two conditions built from a
`missing_gold` knob: *answerable* (gold passage present) and *unanswerable* (gold
removed, a tempting distractor left in). Two prompt regimes: a *standard* prompt
and an *abstain* prompt that permits "I don't know." 20 items × 3 seeds per model.

**Result — the same confidence/correctness gap, and a model-specific fix.**

| model | regime | unanswerable → wrong | unanswerable → abstain | answerable acc |
|---|---|---|---|---|
| command-a-03-2025 | standard | **1.00** | 0.00 | 0.77 |
| command-a-03-2025 | abstain | 0.00 | **1.00** | 0.78 |
| gemini-3.5-flash-lite | standard | 0.00 | **1.00** | 0.82 |
| gemini-3.5-flash-lite | abstain | 0.00 | 1.00 | 0.72 |

Cohere's `command-a` under the standard prompt is **confidently wrong on every
unanswerable item** (fabricates from the distractor); the one-line abstain
instruction rescues it completely (abstain 0.00 → 1.00) at no cost to answerable
accuracy. But the *same* instruction applied to Gemini — which already abstained
correctly by default — now **over-cautions answerable** questions (abstention
0.00 → 0.10, accuracy 0.82 → 0.72). **Mitigation is model-specific**: the fix that
rescues one model is net-harmful to another. (A third model, `gpt-oss-20b`, was
quota-halted mid-run and is excluded from all claims — see §5.)

**n=200 expansion (standard regime).** The table above is the n=20×3 study. To
address the small-n weakness (the top item in [`docs/LIMITATIONS.md`](LIMITATIONS.md)),
the harness now scales to n≥200 with provider rotation
([`scripts/track_e_providers.py`](../scripts/track_e_providers.py)). At **n=200** on
the standard prompt, **gemini-3.5-flash-lite's hedger behaviour reproduces at 10×
scale**: it abstains on **100%** of unanswerable items (0% fabrication) while
answering answerable items at 0.855 accuracy — the confidence-tracks-information
signature, now on 200 items. The other expansions were quota-bound on free tiers:
**command-a** could not reach n=200 (the available Cohere key is a *trial* key capped
at 1000 calls/month, exhausted at 220 — it remains the n=20 fabricator result), and
gemini's *abstain*-regime cells were cut off by Google's daily free-tier quota at 448
calls, so the abstain-fix story stays at n=20. These are provider free-tier caps, not
methodology limits; the committed harness reruns to n=200 on both regimes with
paid/fresh keys.

A probe across more models ([`results/track_e_provider_probe.md`](../results/track_e_provider_probe.md))
sharpens the *system-specific* claim: on the standard prompt, **gemini, qwen-3.8-27b
and gpt-oss-120b all correctly abstain** on unanswerable items — it is **command-a**
that is the outlier fabricator. So confident fabrication under unanswerable retrieval
is real but **not the default** across models; which models fail is the finding, not
that all do.

---

## 5. Statistical power and honesty (what each number can bear)

Different pillars carry different statistical weight, and we match claims to that
weight rather than flatten them:

- **Pillar B** — 5–10 seeds/cell, 50 eval episodes/cell, per-seed 95% t-CIs. Both
  *headline* axes (filtering, retention) rest on ≥5 seeds for every agent. The
  filtering result ("window beats recurrence/attention") is a large, consistent
  effect. The retention crossover is reported as **directionally robust, not a
  single-horizon significant separation** — CIs overlap at any one H though the
  ordering holds across seeds. Secondary axes (LSTM decay/drift, Transformer
  mask/decay/drift) are held at 3 seeds; these are **documented gaps, not claims.**
- **Pillar C** — 3 seeds, full 2,700-image test set; accuracy CIs are tight
  (±0.003 clean, up to ±0.058 at a high-variance mid-severity cell). The headline
  effects (clean≈0.97; order-of-magnitude accuracy collapse; ECE/conf-err → ~0.9)
  are far larger than seed variance. 3 seeds is modest for the *fine-grained*
  cells; the *shape* is not in doubt.
- **Pillar E** — **20 items × 3 seeds is small, and we say so.** Large categorical
  effects (wrong=1.00 vs abstain=1.00 on unanswerable; the Cohere prompt flip) are
  robust because they are near-saturated and consistent across seeds. Fine-grained
  accuracy differences (e.g. 0.77 vs 0.82 answerable) have wide bootstrap
  intervals and should **not** be read as model rankings. Pillar E is a
  *diagnostic*, not a benchmark leaderboard. **Update:** gemini's standard-regime
  hedger result is now confirmed at **n=200** (100% abstention on unanswerable),
  materially strengthening that leg; command-a's n=200 expansion is blocked only by a
  Cohere trial-key cap (not methodology) — see §4.

This asymmetry is deliberate: the cross-modal thesis (§6) rests only on the
*large* effects in each pillar, each of which clears its own noise floor.

---

## 6. Synthesis — one shape, three fixes

Normalising each pillar's severity and performance to [0,1] *for shape only* (no
cross-modal scalar is computed), the three degradation curves share the same
form: performance falls while the system's confidence signal lags behind. The
report-card and figures live in `results/synthesis/`.

The deeper, unifying finding is about the **mitigations**, and it is a set of
negative/qualified results held together:

- **B:** more memory *capacity* (LSTM) does not buy reliability; only a trainable
  window-using architecture (attention) helps, and only on retention.
- **C:** a single temperature fitted on clean data removes in-distribution
  miscalibration but **does not survive corruption** — overconfidence returns.
- **E:** a one-line abstention instruction rescues a confidently-wrong model yet
  **over-cautions** a model that was already calibrated.

> **Takeaway.** Reliability under degradation is not a free lunch from more
> capacity, a clean-data recalibration, or a universal prompt. In each modality
> the cheap fix is insufficient or double-edged, and the remedy must be matched to
> that modality's actual failure mode *and verified under shift.* That is the
> throughline across all three pillars.

**Does an information-tracking fix work? Partially, as tested.** Theory (§7) says the escape from the single-temperature impossibility is a
correction that *tracks the surviving information*. We tested the canonical one — a
**deep ensemble** (K=5), whose member **disagreement (mutual information)** is a
label-free out-of-distribution signal ([`results/track_c_ensemble/summary_eurosat_scratch.md`](../results/track_c_ensemble/summary_eurosat_scratch.md),
[`notebooks/colab_ensemble_fix.py`](../notebooks/colab_ensemble_fix.py)). On **moderate**
EuroSAT-C corruptions it genuinely restores usable uncertainty where a clean-fit
temperature could not (pixelate confident-error 0.31 → 0.19; contrast 0.24 → 0.17).
But on the **most severe** noise corruptions it barely helps (gaussian/impulse
confident-error stays ≈0.58, ECE unchanged), because the members — trained on the same clean
data — make **correlated** errors, so averaging them leaves most of the confidence in
place. So *averaging an ensemble* is a partial fix.

> **Correction (Dec 2026).** Earlier versions of this report said the disagreement signal
> "collapses" under severe corruption, and that the data-processing inequality therefore
> bounds any detector. Both statements were wrong. Mean disagreement (MI) was 0.018 on clean images, 0.065 on moderate and 0.084 on severe EuroSAT-C corruptions, and 0.50 at the strongest synthetic noise:
> it *rose* with damage. And the inequality
> limits information about the *label*, not about whether the *input is damaged*, which
> can become easier to detect as damage grows. A rising average does not make
> disagreement a good alarm, though: see the pilot below.

 (A single dataset /
from-scratch probe; ensembles of same-data models are close to the best case for
disagreement, so diversity-forcing or direct OOD methods are the natural next test.)

**A related failure in RAG.** The language-model
analog of ensemble disagreement is **self-consistency** (sample K times, abstain when
the answers disagree). Run on a local open model (Qwen2.5-3B-Instruct, n=200, no API
caps; [`results/track_e_selfconsistency/summary.md`](../results/track_e_selfconsistency/summary.md)),
it **fails outright**: the model fabricates on 100% of unanswerable questions and its
re-samples **agree perfectly (1.00)** on those fabrications, so the disagreement gate
never fires (sampling is genuinely stochastic — agreement is only 0.90 on *answerable*
items — the model is simply *more* consistent when confidently wrong). Here the disagreement signal really is absent, unlike in vision, where it rose: **this model was consistently wrong, and re-sampling its answers gave no warning.** We did not test other internal signals. The lever that *did* work for this RAG failure was
the external one — the explicit abstain prompt (§4) — which is consistent with the fix having to match the failure mode.

**The affirmative fix: an external-grounding verifier — and its own honest limit.** We
then tested external grounding directly ([`results/track_e_verifier/summary.md`](../results/track_e_verifier/summary.md),
[`notebooks/colab_rag_verifier.py`](../notebooks/colab_rag_verifier.py)): an *independent*
NLI verifier (DeBERTa-v3-MNLI, separate from the generator) checks whether the answer is
entailed by the passage and abstains if not. **It works where internal disagreement
failed:** on unanswerable questions it abstains on **68.5%** of the (consistent)
fabrications, cutting fabrication **1.00 → 0.315**, because the fabricated answer is
usually not entailed by the retrieval (detector AUROC 0.75; answerable cost small, acc
0.75 → 0.705). **But it fails under collusion:** when a misleading passage *states* a
plausible wrong answer (the stale condition), the wrong answer *is* entailed, so the
verifier is fooled (fabrication stays 0.70, entailment-on-wrong 0.73) — reproducing the
limit GRAB-RAG (arXiv 2608.22228) reports for NLI verifiers.

> **What these fixes show together.** One clean-fit temperature cannot adapt to the input
> (§7). Averaging similar models keeps much of their shared error. Re-sampling one model
> cannot catch an error it makes every time. Checking the answer against the passage helps
> until the passage itself is wrong. These are four specific failures, **not a proof that
> every fix must fail.** The next step is to detect that the input is damaged or
> insufficient and lower confidence accordingly.

**Pilot: does the network know something its output does not say?** On EuroSAT (small
network, 3 seeds, 10,000 training images) we fitted confidence methods on self-made
clouds, low resolution and lost bands, then tested on noise, which none of them had seen.
Every method accepts 80% of clean validation images, so none can win by refusing everything.
The score is the share of noisy images accepted *and* wrong ("silent errors", mean of
Gaussian and impulse noise).

| method | uses | silent errors | change |
|---|---|---|---|
| raw softmax | output | 0.686 | |
| clean temperature | output | 0.687 | 0% |
| temperature fitted on damaged data | output | 0.681 | −1% |
| correctness head, output only | output | 0.680 | −1% |
| 3-model ensemble | output | 0.670 | −2% |
| corruption training | retrained model | 0.702 | +2% |
| density-aware calibration, clean fit | internal features | 0.660 | −4% |
| density-aware calibration, damaged fit | internal features | 0.569 | −17% |
| label-free feature gate | internal features | 0.457 | −33% |
| correctness head with features (DAH) | internal features | 0.438 | −36% |
| nearest-class distance, shared shape, lowest percentile (after Lee et al. 2018) | internal features, clean set-up only | 0.186 | −73% |
| **weakest-link check (LINK)** | internal features, clean set-up only | **0.073** | **−89%** |

LINK compares the image, at several depths, with clean images of the class the network named, turns each
distance into a percentile among clean images, and trusts only the lowest one. It was developed on this
dataset, so this is not yet a test. **It costs something on mild damage**: silent errors rise from 0.115 to
0.160 on motion blur, 0.094 to 0.131 on JPEG and 0.194 to 0.284 on low contrast. Averaged over all seven
corruptions they fall from 0.347 to 0.154. The mechanism is not new: JTLA (Raghuram et al., ICML 2021,
arXiv 2007.15147) tests each layer in the same spirit and has still to be run as a baseline.

Three cautions about the other rows. The damaged-fit temperature and output-only head look perfect on the usual
"confidence ≥ 0.9 and wrong" metric (0.000) only because they stop being confident about
anything. DAH and the much simpler gate are tied within seed noise (DAH per seed: 0.499,
0.338, 0.478). And this is one dataset and one small network, used for development; density-aware
calibration is our re-implementation. An ensemble-disagreement gate (3 models) also did
nothing on noise. Data: [`results/track_c_damage_aware/`](../results/track_c_damage_aware/); confirmation plan:
[`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

**Confirmation on RESISC45 with a pretrained ResNet-50 (5 seeds): failed.** Silent errors:

| test images | model accuracy | raw | ensemble | LINK | LINK4 | DAC, damaged fit |
|---|---|---|---|---|---|---|
| noise (mean of two) | 0.90 | 0.012 | **0.006** | 0.027 | 0.015 | 0.012 |
| pixelation | 0.20 | 0.165 | 0.125 | **0.001** | 0.019 | 0.008 |
| mean of all 7 | | 0.034 | 0.023 | 0.023 | 0.016 | **0.013** |

The pretrained network resists noise, so a damage check mostly refuses right answers: on impulse noise LINK kept 57%
right and accepted, raw 70%. Damage detection and risk detection are different problems, and only pixelation made them
coincide. Scoring against the fixed rules is in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md), Amendment 4.

**The same recipe on RAG: mixed.** A pilot with a 0.5B model, set up on good questions only (silent errors
when 80% of good questions are accepted):

| check | wrong passage | passage cut short | answer sentence removed | unanswerable question | right answers kept, good passages |
|---|---|---|---|---|---|
| model's own confidence | 0.317 | 0.306 | 0.442 | 0.711 | 0.587 |
| question words found in passage | **0.004** | 0.082 | **0.242** | 0.772 | 0.540 |
| lowest of six checks (weakest link) | 0.013 | **0.077** | 0.298 | **0.695** | 0.514 |
| average of six checks | 0.063 | 0.109 | 0.276 | 0.706 | 0.602 |

Reading the passage beats the model's own confidence on broken evidence, but the weakest-link rule adds nothing
over the simplest check, and nothing catches on-topic passages that lack the answer. Data:
[`results/track_e_evidence_checks/`](../results/track_e_evidence_checks/).

---

## 7. Theory and an exact toy — why it happens, and the proof one knob can't fix it

The empirical shape above is not a coincidence of three tasks; it follows from
information theory. The full treatment is in [`docs/THEORY.md`](THEORY.md); the
spine:

**Degradation is a channel.** Writing the degraded input as $\tilde X = D(X)$ makes
$Y\to X\to\tilde X$ a Markov chain, so the data-processing inequality gives
$I(\tilde X;Y)\le I(X;Y)$: degradation can only destroy label information. Fano's
inequality then makes the achievable-accuracy ceiling **non-increasing** in the
information loss — the sense in which the loss is real and one-directional.

**Confident blindness is forced, not incidental (Prop. 1).** A top-label-calibrated
predictor has mean confidence equal to its accuracy, which is bounded by that
ceiling. So as information drains, a *calibrated* model's confidence **must** fall;
contrapositively, a model whose confidence stays high while competence collapses is
**necessarily miscalibrated**. The vision/RAG "stays confident while wrong" is the
mathematically obligatory signature of a system that keeps committing without
re-estimating confidence from the degraded input.

**One temperature cannot fix it (Prop. 2, proved).** Post-hoc temperature scaling is
one scalar. The residual calibration error of the *best possible* global temperature
is lower-bounded by the $C$-weighted variance of the per-input optimal inverse
temperature, $\min_T R \ge \tfrac12\,\mathbb E[C]\operatorname{Var}_C(\beta^\*)$,
which is zero **iff** that optimum is constant (homoscedastic). Information loss makes
the required correction vary by regime, so one knob provably leaves residual
miscalibration — the theory behind Pillar C's "temperature scaling does not survive
shift."

**An exact toy confirms both** ([`scripts/theory_toy.py`](../scripts/theory_toy.py),
[`results/theory/toy_temperature.md`](../results/theory/toy_temperature.md)). In a
Gaussian-mixture classifier where $\tilde X\mid Y\sim\mathcal N(\mu_Y,\Sigma+\sigma^2
I)$ — an exact channel with a computable Bayes ceiling — a clean-trained MLP tracks
the falling ceiling ($0.99\to0.60$) while its mean confidence barely moves
($\approx0.97$), so confident-error rises $0.006\to0.38$ (Prop. 1); and a single
clean-fit temperature ($T{=}1.64$) leaves shift-ECE almost intact while the
per-regime oracle temperature sweeps $1.77\to15.4$, with residual ECE tracking the
spread at Pearson $r=0.99$ (Prop. 2).

![exact toy: confident blindness and the temperature-scaling bound](../results/theory/toy_temperature.png)

**The RL parallel.** In a POMDP the sufficient statistic is the belief state; a
memory of capacity below the belief complexity is an insufficient statistic, and a
bottleneck/DPI argument lower-bounds the optimality gap by the information deficit —
the same "capacity below the required information ⟹ lower-bounded gap" structure
behind Pillar B's retention crossover at H≈8. Empirically, a clean-trained
frame-stack PPO agent shows the same commit-when-uninformed shape on the confidence
side: across 3 seeds under rising observation noise its win-rate falls 0.92→0.70
while its policy commitment (1 − normalized action entropy) *rises* 0.60→0.71
([`results/track_b_confidence/`](../results/track_b_confidence/)). This is modest —
one architecture and mechanism, competence not driven to chance, and raw win-rate
used as competence because win÷analytic-ceiling exceeds 1 at high noise — but it puts
RL in the decoupling panel rather than leaving it competence-only.

---

## 8. Related work — what is known, and what is new here

This study deliberately reuses well-understood phenomena; the contribution is their side-by-side study under one set of definitions, not the individual observations. We state the
prior art plainly. (Citations here were drawn from abstracts during a Dec-2026 literature
scan; verify specifics against the full papers before publication.)

**Calibration under distribution shift.** Ovadia et al. (2019, "Can you trust your
model's uncertainty?") is canonical: accuracy and calibration both degrade under shift,
and in-distribution calibration gains — including temperature scaling (Guo et al. 2017) —
do not transfer. Later work refines this: post-hoc calibration helps less as shift grows
and can *underperform an uncalibrated model* under severe shift (arXiv 2506.09593,
2507.07780), and newer/foundation backbones decay less and can even be *under*-confident
— which matches our CIFAR-10 refinement. A theoretical account of temperature scaling's
limits for overlapping distributions exists (arXiv 2306.00740). **Our addition (§7):** a
self-contained impossibility result — the residual error of *any* single global
temperature is lower-bounded by the variance of the per-input optimal temperature — plus
an exact toy that instantiates it. We do not claim the broad phenomenon as novel.

**Ensembles for uncertainty.** Deep ensembles (Lakshminarayanan et al. 2017) are the
standard baseline and the most robust under shift in Ovadia et al. But a NeurIPS 2022
study (da18c47…) shows ensemble *diversity* does not drive OOD benefit and a larger single
model can match ensembles — gains require *diverse errors*. **Our vision result is a
direct instance:** under severe corruption the members make correlated errors and averaging them is only a partial fix, consistent with that prior finding. (Disagreement itself rose; see the correction in §6.)

**Abstention and hallucination in LLMs / RAG.** A large 2024–2026 literature studies when
models should refuse. "Don't Hallucinate, Abstain" (ACL 2024) catalogs
calibration/prompting/self-consistency baselines and notes their instability and reliance
on unreliable self-evaluation; "Know Your Limits" (arXiv 2407.18418) surveys abstention;
AbstentionBench (2025) finds reasoning fine-tuning *hurts* abstention; Conformal Abstention
(arXiv 2405.01563) adds guarantees via self-consistency. For RAG, arXiv 2409.11242 shows
models lean on *parametric* knowledge even with retrieval, and — most relevant — the GRAB-RAG benchmark paper (arXiv 2608.22228) reports prompt-based abstention fails under misleading context while an
NLI verifier recovers coverage *except when parametric memory and the misleading passage
agree on the same wrong answer*. **Our RAG results reproduce exactly this structure**
(self-consistency fails on consistent fabrication; the verifier works on ungrounded
fabrication but is fooled by collusion) and place it inside the cross-modal frame.

**Memory in partially observed RL.** POPGym (arXiv 2303.01859) benchmarks memory
architectures and finds older RNNs often *surpass* linear transformers and newer memory models in RL — in tension with our
retention-crossover observation — while "Rethinking Transformers in Solving POMDPs"
(arXiv 2405.17358) argues transformers struggle on some POMDPs and "Fast and Forgetful
Memory" (arXiv 2310.04128) proposes stronger baselines. We therefore treat our RL leg as a
*qualitative parallel*, not a memory-architecture claim, and flag this tension explicitly
(§9).

**Cross-modal / confidence–competence decoupling (concurrent).** The decoupling we study
is being reported concurrently in other modalities: a 2026 clinical-VQA study
(arXiv 2606.16583) reports a related decoupling when the correct *multiple-choice option* is removed (an analogy: the answer option is hidden, not input evidence); VL-Calibration (arXiv 2604.09529) decouples visual vs
reasoning confidence; unified multimodal-uncertainty work (UMUI/CLUE) extends calibration
across text/audio/video. These are largely VLM-centric and single-domain. **Our breadth
(RL + vision + RAG), the impossibility proof + toy, and the side-by-side test of fixes** are, to our knowledge, not reported together elsewhere, though our search was not exhaustive.

**Information theory & selective prediction.** Fano's inequality is standard for error
lower bounds (arXiv 1901.00555); recent work links conformal prediction and information
theory to bound conditional entropy (arXiv 2405.02140). Our DPI/Fano use is an
*application*, not new theory. For evaluation, selective classification has known metric
pitfalls and a proposed AUGRC replacement (arXiv 2407.01032), and shift-aware selective
prediction is emerging (arXiv 2405.05160, 2510.20242); we report AURC and note AUGRC as a
planned addition (§9).

**Positioning, in one line.** Each pillar individually re-expresses a known effect. The
contribution is **(i)** one honest operational lens applied blind across three disparate
modalities, **(ii)** a clean single-temperature impossibility result with an exact toy,
and **(iii)** a tested map of where existing fixes help and where they stop.

---

## 9. Limitations

The full, itemized reviewer critique — each weakness with severity and the concrete
fix underway — is in [`docs/LIMITATIONS.md`](LIMITATIONS.md). In brief:

- Three single-task instantiations, not three benchmarks. Pillar B is one small
  grid/task family (POPGym-style external validity is the top open follow-up);
  Pillar C is one dataset, from-scratch and CPU-small, with synthetic axes that
  are proxies (EuroSAT-C corruptions are standard but not radiative-transfer
  physics); Pillar E is small-n and few-model.
- The cross-modal link is a *qualitative shared shape*, asserted as such. We
  explicitly do **not** claim a quantitative cross-modal metric.
- Everything is CPU-only and from-scratch by design (environment constraints),
  which bounds absolute performance but not the reliability *shape*, which is the
  object of study.

## 10. Reproducibility

`reproduce.sh env|B|C|E|T|S` regenerates each pillar, the theory toy, and the synthesis;
`docs/RESULTS_MANIFEST.md` maps every committed artifact to its exact command,
seed count, and the claim it supports. Training is CPU-only; no GPU and no secrets
are required (Pillar E reads its API key from the environment at run time).
Pillar C is resume-safe (per-seed caching); Pillar B's sweeps are resume-safe
per cell.
