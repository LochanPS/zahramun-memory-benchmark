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
