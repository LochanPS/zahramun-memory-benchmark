# Research plan

Written 26 December 2026, **before** the confirmation run. The decision rules below are fixed.
Any later change will be added as a dated note, not edited in.

## Question

**When an input is damaged, does the network carry a warning that its output does not report,
and can that warning be used on kinds of damage it has never seen?**

Earlier work here showed models staying confident while failing. This asks what to do about it.

## Why this question

Pilot on EuroSAT (small network, 3 seeds, noise never seen while fitting, every method accepting
80% of clean validation images). "Silent errors" are images accepted *and* wrong.

| family | methods | change in silent errors |
|---|---|---|
| reads the output only | clean temperature, damaged-data temperature, output-only head, 3-model ensemble | 0% to −2% |
| reads internal features | density-aware calibration (clean fit, damaged fit), feature gate, head with features (DAH) | −4%, −17%, −33%, −36% |

The cleanest comparison is the same head with and without features: −36% against −1%.

The RAG results fit the same pattern but do not prove it: self-consistency, which reads only the
model's answers, caught none of the fabrications, while a verifier that reads the passage cut them
from 100% to 31.5%.

## What is and is not new

- **Not new:** feature distance as an out-of-distribution signal; density-aware calibration
  (arXiv 2302.05118); training on corruptions; abstention.
- **Possibly new, to be checked against the literature before any claim:** a controlled comparison of
  output-only and feature-based fixes at equal usefulness, on damage families left out of fitting; and
  the finding that a standard metric ("confidence ≥ 0.9 and wrong") rewards methods that simply stop
  being confident.
- **We do not claim a new best method.** DAH and the simple gate were tied in the pilot.

## Confirmation run

`python notebooks/colab_damage_aware.py --dataset resisc45 --backbone resnet50`

RESISC45, ImageNet-pretrained ResNet-50, 5 seeds, two left-out families: noise (tested on Gaussian
and impulse noise) and resolution (tested on pixelate and motion blur). RESISC45 was used earlier in
this project to measure the failure, but never to develop these fixes.

Primary metric: silent-error rate at 80% clean coverage, averaged over the two unseen test sets of
each left-out family. Thresholds are set on validation images not used for fitting.

| # | claim | passes if | if it fails |
|---|---|---|---|
| H1 | Features carry a warning the output lacks | DAH is at least 25% below HEAD_out for **noise**, and lower in all 5 seeds | Drop the main claim. Report that the pilot did not replicate |
| H2 | It holds for a second kind of damage | the same, at least 10%, for **resolution**, in at least 4 of 5 seeds | Limit the claim to noise |
| H3 | Output-only fixes do not help | T_clean, T_degr, HEAD_out and ENS are each within 10% of raw, for noise | Name the exception in the paper |
| H4 | DAH is worth its extra parts | DAH is at least 15% below both GATE and DAC_degr, for noise | Recommend the simplest method that ties it. No method claim |
| H5 | It does not cost usefulness | "accepted and right" for DAH on clean test images is within 2 points of raw | Report the cost next to every gain |

H1 decides whether there is a paper. H4 failing is likely, given the pilot, and acceptable.

## After the confirmation run

1. **RAG, same question.** Compare a head on the model's own answer signals with one that also reads
   the passage, on question types left out of fitting. At least 200 questions, two or more models.
   Start only if H1 passes.
2. **Check density-aware calibration against the authors' code.** Ours is a re-implementation.
3. **Verify every citation by opening the paper.** Several were read only as search snippets.
4. **Paper**, 4 pages: question, metric, vision result, RAG result, limits. The RL study stays in
   this repository as background and is not a leg of the paper: its "confidence" is policy commitment,
   a different quantity.
5. **Demo and small library.** Upload or pick a satellite image, damage it with a slider, and see
   ordinary confidence beside damage-aware confidence. The library wraps a PyTorch classifier and
   returns an answer or "input not good enough".

## Known limits

Two satellite datasets, one task type, computer-made damage. "Unseen" means unseen by family, while
some corruptions resemble the damage used for fitting. Even the best pilot method still accepted 44%
of noisy images wrongly.

---

## Amendment 1 — 26 December 2026, before the RESISC45 run

Further development on EuroSAT found a stronger method, so it becomes the main one. H1–H5 above
still get reported as written.

### The method: weakest-link check (LINK)

It is set up on clean images only. It never sees damage.

1. At several depths of the network, measure how far the image is from clean training images of the
   class the network names, using that class's own shape.
2. Turn each distance into a percentile among clean validation images given the same class.
3. Confidence is the **lowest** of those percentiles and the ordinary confidence percentile. One layer
   that does not fit is enough to reject.

### Development result (EuroSAT, small network, 3 seeds, 80% of clean images accepted)

| method | needs damaged data? | silent errors, unseen noise | mean over 7 corruptions |
|---|---|---|---|
| raw softmax | no | 0.686 | 0.347 |
| best earlier method here (DAH) | yes | 0.438 | 0.245 |
| nearest class, shared shape (after Lee et al. 2018), same lowest-percentile rule | no | 0.186 | 0.221 |
| **LINK** | no | **0.073** | **0.154** |

Per seed on unseen noise: 0.092, 0.070, 0.058.

**The cost.** On mild damage LINK is worse than doing nothing: motion blur 0.115 → 0.160, JPEG
0.094 → 0.131, low contrast 0.194 → 0.284. LINK4, a gentler setting, gives 0.145 on unseen noise with
a smaller cost (0.134, 0.109, 0.237).

**What we tried that failed.** Comparing an image with a scrambled copy of itself made things worse.
Measuring distance to the *named* class was no better than to the *nearest* class, so we do not claim
that part matters; the gain comes from class-specific shapes and thresholds and the strict rule.

### Closest prior work

JTLA (Raghuram et al., ICML 2021, arXiv 2007.15147) already tests each layer conditioned on the
predicted class, converts to p-values and combines them, for adversarial and out-of-distribution
inputs. **LINK is a simple member of that family, not a new mechanism.** JTLA must be run as a baseline
from the authors' code before any paper. Magesh et al. (arXiv 2206.09522) combine per-layer
p-values with a multiple-testing rule and must also be cited.

### Added decision rules for RESISC45 + ResNet-50, 5 seeds

| # | claim | passes if | if it fails |
|---|---|---|---|
| L1 | LINK stops silent errors on unseen noise | at least 50% below raw, and lower in all 5 seeds | No vision method claim |
| L2 | It beats the alternatives we ran | at least 25% below each of LEE, GATE, DAC_degr and DAH on noise | Recommend whichever is best |
| L3 | It helps overall, not only on noise | mean over all 7 corruptions at least 25% below raw | Limit the claim to severe damage |
| L4 | The cost is bounded | "accepted and right" on clean images within 2 points of raw, and silent errors on motion blur and JPEG no more than 0.05 above raw | Lead with the cost; use LINK4 if it alone passes |

---

## Amendment 2 — 26 December 2026, after a small RAG pilot, still before the RESISC45 run

We tried the same clean-only recipe on question answering: a 0.5B open model, 260 good questions for
set-up, about 130 per test set. Numbers are silent errors when 80% of good questions are accepted.

| check | wrong passage | passage cut short | answer sentence removed | unanswerable question | right answers kept, good passages |
|---|---|---|---|---|---|
| model's own confidence | 0.317 | 0.306 | 0.442 | 0.711 | 0.587 |
| question words found in passage | **0.004** | 0.082 | **0.242** | 0.772 | 0.540 |
| lowest of six checks (weakest link) | 0.013 | **0.077** | 0.298 | **0.695** | 0.514 |
| average of six checks | 0.063 | 0.109 | 0.276 | 0.706 | 0.602 |

**What held.** Checks that read the passage beat the model's own confidence on broken evidence, as
checks that read internal features did in vision.

**What did not.** The weakest-link rule was no better than simply counting question words found in the
passage, and averaging the checks kept more right answers. Nothing helped on unanswerable questions, where
the passage is on topic but lacks the answer. So **"one recipe works everywhere" is not supported** and must not
be a headline.

**The open problem this exposes.** In both settings we catch evidence that is *broken* and miss evidence
that looks *fine but is not enough*: low contrast in images, on-topic passages without the answer.

### Consequence for the plan

1. The vision method is judged alone by L1–L4.
2. The cross-system claim is reduced to: *checks that read the evidence catch broken evidence better than
   the model's own confidence.* It needs a stronger model and verifier, and at least 500 questions.
3. A weakest-link claim for RAG returns only if, in that run, it has at least 20% fewer silent errors than
   the best single check, averaged over the four test sets, and keeps right answers within 2 points of it.
4. "Looks fine but is not enough" is the target for any new method.

Limits of this pilot: a very small model (61–65% right on good questions), a small verifier given a crude
question-plus-answer statement, and automatic answer matching.

---

## Amendment 3 — 26 December 2026: "would seeing more change my mind?" (exploratory)

**Idea.** Instead of asking whether the input is damaged, train a small add-on to predict whether the
system's *own decision* would change with better evidence. It needs no correct answers. The core notion is
the same-decision probability (Choi, Xue and Darwiche, 2012); learned stopping rules (arXiv 2609.14299) and
learning when to observe (arXiv 2307.02620) are close and must be read in full.

**Memory agent, damage hidden from it.** In a first run (3 agents) an add-on trained on noise and random
masking reached the goal in 59-91% of blackout episodes with looks on about 20% of steps, against 34-45% for random
looks. **That number must not be quoted alone:** blackout looks like the masking used in training, and the damage
detector in that run never looked because of a threshold flaw. A second run (4 agents) trained on one
family of damage and tested on others, with that flaw fixed. Average steps to the goal with 4 looks per
episode (lower is better, 100 = never):

| trained on → tested on | random looks | own uncertainty | damage detector | would it change my mind? | its AUROC |
|---|---|---|---|---|---|
| noise → mask | 56 | 53 | 39 | 33 | 0.55 |
| noise → blackout | 89 | 86 | 79 | 73 | 0.55 |
| noise → drift | 37 | 35 | **12** | 24 | 0.60 |
| mask → drift | 37 | 35 | 33 | 27 | 0.43 |

Trained on mask and tested on noise or decay, no method made a clear difference. On new damage the add-on barely
predicts a change of action (AUROC 0.43-0.60, against about 0.90 when the damage resembled training). It does not reliably
beat the damage detector, and its results vary widely between agents.

**RAG.** On on-topic passages without the answer, a kind never seen in training, silent errors fell from 0.775
(own confidence) to 0.615, against 0.702 for an add-on trained to spot hidden text. Right answers kept: 0.589
against 0.610. This is one small model, and 0.615 is still poor.

**Verdict.** The question stands; this learned solution does not yet, because it learns the kinds of damage it was
shown. LINK generalises to new damage because it is set up on clean data only, but cannot tell damage that
matters from damage that does not. The next candidate must do both without training on damage. Before building it we fix
the rule: on held-out damage it must beat both the damage detector and own uncertainty in at least two of the three
systems, or it is dropped. Data: [`results/decision_change_pilot/`](../results/decision_change_pilot/).

---

## Amendment 4 — 26 December 2026: outcome of the RESISC45 confirmation run

Averages over 5 seeds. "In all seeds" conditions need the per-seed file and are only decided here where the averages
already settle them.

| rule | result | verdict |
|---|---|---|
| H1 DAH ≥ 25% below HEAD_out, noise | 0.0150 against 0.0155 (3%) | **fails** |
| H2 the same, ≥ 10%, resolution | 0.025 against 0.070 (64%) | average passes; 4 of 5 seeds not checked |
| H3 output-only fixes within 10% of raw, noise | T_degr +13%, HEAD_out +29%, ensemble −54% | **fails**; the ensemble helps |
| H4 DAH ≥ 15% below GATE and DAC_degr, noise | 0.015 against 0.014 and 0.012 | **fails** |
| H5 DAH keeps clean usefulness | 0.785 against 0.777 | passes |
| L1 LINK ≥ 50% below raw, noise | 0.027 against 0.012, more than double | **fails: no vision method claim** |
| L2 LINK ≥ 25% below LEE, GATE, DAC_degr and DAH, noise | below LEE only | **fails** |
| L3 LINK ≥ 25% below raw, mean of 7 | 0.023 against 0.034 (−31%) | passes, only because of pixelation |
| L4 bounded cost | clean right −0.8 points; blur +0.013, JPEG +0.015 | passes |

As H1 said it would, this ends the "features carry a warning" paper. **Lesson:** noise did not hurt this network, so
detecting it was detecting the wrong thing. We note, after the fact and so not as a claim, that LINK4 and DAC_degr had
the lowest averages over all 7 corruptions.

## Amendment 5 — 26 December 2026: the decision-risk check, fixed before any of its code was run

**Rule, the same for every system.**

> risk = (1 − u) × own uncertainty + u × (share of believable alternatives that change the decision)

`u` is how unlike clean data the input looks: the fraction of held-out clean inputs that look more normal, to the
4th power. Alternatives come from clean data only. No damaged example is used anywhere.

| | own uncertainty | `u` from | believable alternatives |
|---|---|---|---|
| Memory agent | 1 − probability of its action | distance to the nearest clean 4-step histories | each remembered reading taken as the true one (4), and 4 random clean target positions |
| Vision | 1 − probability of its label | LINK's worst layer percentile | the image rebuilt from the 8, 16, 32 and 64 main patterns of clean 8×8 patches; the share is 1 − mean probability of the original label |
| RAG | 1 − answer probability | to be fixed before it is run | to be fixed before it is run |

**Pass rules.** *Agent* (4 trained agents, five kinds of damage, 4 looks per episode): fewer average steps to the goal than both
own uncertainty and the learned damage detector, in at least 3 of 4 agents. *Vision* (EuroSAT, 3 seeds): mean silent errors
over 7 corruptions below both raw and LINK4 in all 3 seeds, with clean "accepted and right" within 2 points of raw. EuroSAT was used
for development, so a pass there still needs RESISC45. *RAG* is run only if at least one of these passes, because the check needs
two of three. **Ablation:** if `u` alone does as well, the alternatives add nothing and we say so.

**Known relatives.** Feature squeezing (Xu et al., 2017) and PixelDefend (arXiv 1710.10766) also compare or clean inputs, for
adversarial attacks. The vision leg alone is therefore not new.


### Outcome, memory agent: fails

Average steps to the goal with 4 looks per episode, over five kinds of damage and 4 agents (lower is better):

| random looks | own uncertainty (entropy) | learned damage detector | `u` alone | alternatives alone | decision risk |
|---|---|---|---|---|---|
| 41.7 | 40.1 | **33.5** | 33.9 | 37.7 | 36.9 |

It beat both rivals in 1 of 4 agents and needed 3. The ablation also goes against it: `u` alone did better, so the
alternatives added nothing here. Two causes, both seen in the data: it reacts to old bad readings when the newest one is
fine, and when every reading is missing they agree with each other, so nothing looks wrong. Data: [`results/decision_risk/`](../results/decision_risk/).

### Outcome, vision on EuroSAT: passes, on development data

Silent errors with 80% of clean images accepted, 3 seeds:

| | noise (mean of two) | mean of 7 | per seed | right kept on clean |
|---|---|---|---|---|
| raw | 0.686 | 0.347 | 0.320, 0.359, 0.363 | 0.777 |
| LINK4 | 0.145 | 0.168 | 0.155, 0.188, 0.162 | 0.786 |
| LINK | 0.073 | 0.154 | 0.146, 0.156, 0.161 | 0.783 |
| `u` alone | 0.047 | 0.165 | 0.160, 0.173, 0.163 | 0.768 |
| **decision risk** | **0.042** | **0.129** | 0.115, 0.141, 0.130 | 0.780 |

Here the full rule beats `u` alone, so the alternatives and own uncertainty do add something, unlike in the agent. **Costs
against raw:** motion blur 0.115 to 0.138, pixelation 0.202 to 0.234, JPEG 0.094 to 0.106, low contrast 0.194 to 0.239.

**This is not a confirmed result.** LINK also looked strong on this dataset and network, then failed on RESISC45 with
ResNet-50. With the agent leg failed, the method survives only if it passes on RESISC45 and on RAG.
