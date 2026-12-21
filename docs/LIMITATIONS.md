# Limitations — the honest reviewer's case against this study

This is the document a hostile-but-fair reviewer would write, written by us first.
Every item is a real weakness; for each we give the **severity**, the **strongest
form of the objection**, and the **concrete fix** with its current status. Nothing
here is hedging-for-show: where a weakness is fatal to a particular claim, we say the
claim is not yet supported.

The project's headline is a *cross-modal reliability law* — information loss lowers
competence while expressed confidence lags, and the cheap per-domain fix does not
restore the coupling. The limitations below bound how strongly that law can be
asserted today: it is **evidence across three diagnostics plus a proof and an exact
toy**, not a benchmark result or a universal theorem.

---

## 1. Track E is small-n — the single biggest weakness

**Severity: high (fatal to quantitative RAG claims; not to the qualitative split).**

The published RAG calibration numbers rested on **n = 20 items × 3 seeds** for two
complete models (command-a, gemini). Twenty items cannot support model *ranking* or
trust in small accuracy gaps; a handful of idiosyncratic questions could move any
cell. A reviewer is right to say "this is an anecdote with error bars."

**Strongest form:** the "command-a fabricates 100% / gemini hedges" contrast could
be an artifact of which 20 SQuAD items were drawn.

**Fix (underway in this iteration).** The harness now scales to **n ≥ 200 items per
condition** with multi-provider capacity pooling
([`scripts/track_e_providers.py`](../scripts/track_e_providers.py),
[`scripts/track_e_calibration.py`](../scripts/track_e_calibration.py),
`track_e/data/squad_n220.jsonl`). Runs for command-a, gemini and a third model
(qwen-3.8-27b) at n = 200 are being produced and will replace the n = 20 cells, with
item-level bootstrap CIs (2000×) that bound *item sampling*, not just the degradation
seed. Until those land, treat the RAG leg as **directional** (the fabricate-vs-hedge
*shape* is robust; exact rates are not). A fuller fix is many models × many items to
turn "model-specific" into a quantitative map of who needs which intervention.

---

## 2. The shared information-loss axis is normalized, not physically commensurable

**Severity: medium–high (bounds what "one law" can mean).**

The cross-modal figure puts vision severity, RAG passage-presence, and RL
observation noise on a common $\lambda\in[0,1]$ axis by **per-modality
normalization**. These are not the same physical quantity: a vision severity of 0.5
and a RAG $\lambda=0.5$ are not "equal information loss" in bits. Averaging across
them would be a fake scalar, and we deliberately do not compute one.

**Strongest form:** "one law on one axis" overstates it; you have three analogies
sharing a *shape*, aligned by a normalization you chose.

**Fix / defense.** (a) We never report a cross-modal scalar; the normalization is
explicitly "shape-only," and the report card keeps each modality in its native units.
(b) [`docs/THEORY.md`](THEORY.md) supplies the *commensurable* quantity the
normalization is a proxy for — mutual information $I(\tilde X;Y)$ — and the exact toy
([`results/theory/toy_temperature.md`](../results/theory/toy_temperature.md)) makes
the axis physical in one case (noise variance $\sigma^2$ with a computable Bayes
ceiling). The honest claim is a *shared mechanism with one proxy axis*, not a single
measured quantity. The decisive fix — a single task expressible in all three
modalities with a common bit-metric — is named as future work, not done.

---

## 3. The RL leg has no native confidence readout — it is a half-leg

**Severity: medium (RL supports the competence half of the law, not the confidence
half).**

The law has two halves: competence falls (Panel A) and confidence fails to follow
(Panel B). Vision and RAG contribute to *both*. RL (Track B) has, in the published
logs, **only a competence axis** (optimality gap vs. a Bayes-optimal filter) and no
confidence signal, so it is **omitted from the decoupling panel**. A reviewer can
fairly say the "cross-modal" confidence finding is really *bi*-modal (vision + RAG),
with RL supporting only the setup.

**Strongest form:** the most striking panel (confidence doesn't track competence)
has n = 2 modalities, not 3.

**Fix (done).** The RL confidence readout — the policy's action-distribution entropy
(reported as *commitment* = 1 − normalized entropy) — has now been **run (3 seeds)**
and added to Panel B ([`results/track_b_confidence/`](../results/track_b_confidence/),
[`scripts/rl_confidence.py`](../scripts/rl_confidence.py)). As observation noise rises
the agent's **win-rate falls 0.92 → 0.70 while its commitment rises 0.60 → 0.71** — it
keeps acting *more* decisively as it degrades, the RL face of the same commit-when-
uninformed shape, so the decoupling panel is now genuinely tri-modal. Honest scope
kept: one architecture (frame-stack), one mechanism (noise), competence does not reach
chance, and raw win-rate is used as C because win ÷ analytic-ceiling exceeds 1 at high
noise (the ceiling is not a valid upper bound there) — so RL is the softest of the
three legs, but it is no longer merely competence-only.

---

## 4. Track B's Bayes ceilings were hand-curated

**Severity: medium (reproducibility, not correctness-in-principle).**

The optimality-gap ceilings for the RL panel were **transcribed constants** in the
synthesis scripts (sourced from `results/beacon_SUMMARY.md`), not recomputed from raw
episode logs at synthesis time. That breaks the "every number is checkable from raw"
spine for exactly one track, and invites the worry that a curated number drifted from
what the raw data supports.

**Strongest form:** the RL ceilings are asserted, and a transcription error would be
invisible.

**Fix (underway, H5).** Recompute the ceilings from the raw CSVs
(`results/*.csv`) with [`scripts/optimal_filter.py`](../scripts/optimal_filter.py) at
synthesis time, replacing the curated constants in
[`scripts/synthesize_reliability.py`](../scripts/synthesize_reliability.py) and
[`scripts/crossmodal_law.py`](../scripts/crossmodal_law.py), **keeping the curated
values as a cross-check** and reporting any discrepancy. Until merged, the RL ceilings
should be read as curated-from-our-own-summary, not freshly reproduced.

---

## 5. CPU-only, small, from-scratch backbones  —  now tested on a pretrained GPU backbone

**Severity: medium → largely answered for vision (bounds absolute numbers; the shape holds on a strong backbone).**

Every model is trained from scratch on CPU at modest scale: a small ResNet for
vision, vanilla PPO agents for RL, and the toy is a 64-unit MLP. Absolute accuracies
are therefore not competitive, and a reviewer can ask whether confident blindness is
an artifact of under-trained, under-parameterized models that a large pretrained
backbone would not show.

**Strongest form:** big calibrated foundation models might not fail this way, making
the finding a small-model curiosity.

**Fix / evidence.** (a) We already checked backbone-invariance *within* the small
regime: a much smaller CNN shows the same vision pattern, so it is not a
single-architecture quirk. (b) The literature (Ovadia et al. and successors) shows
that *large* pretrained models also degrade in calibration under distribution shift,
so the direction is not small-model-specific. (c) The exact toy proves the mechanism
is information-theoretic, not capacity-dependent. (d) **Now run (not just prepared):**
an ImageNet-pretrained **ResNet-50** was trained on a free GPU across EuroSAT,
RESISC45 and CIFAR-10 (3 seeds; [`results/track_c_gpu/summary.md`](../results/track_c_gpu/summary.md)).
On the EO datasets the strong, well-calibrated pretrained model (clean acc 0.975 /
0.863, clean ECE ~0.01) is **still confidently blind** under severe corruption (peak
confident-error 0.44 / 0.17; clean-fit temperature still fails) — so the finding is
**not a small-from-scratch-model artifact.** Honest refinements kept: the pretrained
backbone is *less* confidently blind than the from-scratch one (EuroSAT peak
confident-error 0.90 → 0.44 — a stronger model **reduces but does not eliminate** it,
matching Ovadia et al.); and on **non-EO CIFAR-10** calibration still breaks under
shift (ECE up to ~0.46) but the model goes **under-confident** rather than confidently
wrong (peak confident-error 0.09), so the dangerous confidently-*wrong* direction is,
in this setup, clearer on EO than on natural images. The remaining open piece is a
non-EO dataset where the confidently-blind direction is as sharp as on EO (e.g. a
higher-resolution natural-image set, or real CIFAR-10-C).

---

## 6. Synthetic degradations are proxies

**Severity: medium.**

Several degradations are constructed, not sampled from the world: the vision
"cloud/band-drop" axes are synthetic (the EuroSAT-C/RESISC45-C real corruptions
mitigate but are still standard ImageNet-C-style, not radiative-transfer physics);
the RAG "unanswerable" condition is *synthesized* by removing the gold passage and
leaving a distractor (you cannot retrieve a passage that is guaranteed to omit the
answer without constructing it); the RL degradations are parametric noise/blackout
models. Real deployment degradations may differ in structure.

**Strongest form:** the systems fail on *our* corruptions; real-world corruptions
could be easier or qualitatively different.

**Fix / defense.** We pair every synthetic axis with a standard real one where
possible (EuroSAT-C, RESISC45-C), and the key refinement — confident blindness is
**gated by true information loss**, switching on only when a corruption actually
destroys signal — is itself evidence that the *mechanism* (not the specific
corruption) drives the effect. The construction of the RAG unanswerable set is
documented, not hidden. Broader real-degradation coverage is future work.

---

## 7. The throughline was found post-hoc

**Severity: medium (a philosophy-of-method objection, honestly conceded).**

The three tracks were built first; the unifying "confident blindness under
information loss" framing was recognized *after* the results existed. Post-hoc
narrative is a known way to over-fit a story to noise, and a reviewer is right to be
suspicious of a law that was not pre-registered.

**Strongest form:** the unification is a story told over three separately-motivated
experiments, selected because they happened to rhyme.

**Fix / defense.** (a) The operational definitions (λ, competence C, unwarranted
confidence U) are applied **identically and blind** across modalities *after* fixing
them, and negatives are kept (mild vision corruptions where calibration holds; gemini
that hedges instead of fabricating) rather than discarded — the opposite of
cherry-picking. (b) The *predictions* the framing makes are now tested prospectively:
the theory predicts confident blindness should appear **only** in the
high-information-loss regime, and the vision mild/severe split and the toy's
$\sigma$-sweep are confirmations of a prediction the framing makes, not just
re-descriptions. (c) We state plainly that this is a **diagnostic synthesis**, not a
pre-registered confirmatory study; the exact toy and the proofs in
[`docs/THEORY.md`](THEORY.md) are the part that does not depend on narrative.

---

## Summary table

| # | Limitation | Severity | Fix status |
|---|---|---|---|
| 1 | Track E n = 20 | high → **partly addressed** | gemini standard regime **run at n=200** (hedger confirmed); command-a n=200 blocked by Cohere trial cap (stays n=20); probe shows fabrication is system-specific (results/track_e_provider_probe.md) |
| 2 | Normalized, non-commensurable axis | med–high | mutual-information proxy in THEORY.md; single-task test is future work |
| 3 | RL lacks confidence readout | medium → **addressed** | policy-entropy U **run (3 seeds)** and in Panel B: win 0.92→0.70 while commitment rises 0.60→0.71 (results/track_b_confidence) |
| 4 | Track B ceilings hand-curated | **done (H5)** | recomputed from raw (results/track_b_ceilings.json); curated kept as cross-check (max \|Δ\| 0.066) |
| 5 | CPU small from-scratch backbones | medium → **largely answered** | pretrained ResNet-50 on GPU **still confidently blind** on EO (results/track_c_gpu); reduces-not-eliminates; CIFAR-10 refinement kept |
| 6 | Synthetic degradations | medium | paired with real corruption sets; broader coverage is future work |
| 7 | Post-hoc throughline | medium | blind identical definitions, negatives kept, predictions tested, toy+proof narrative-free |

The load-bearing honest statement: **the proofs and the exact toy are secure; the
three empirical legs are diagnostics whose shape is robust but whose magnitudes and
generality are bounded by the items above — several of which are being closed in the
current iteration.**
