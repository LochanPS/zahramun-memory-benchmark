# Track C — GPU replication (pretrained backbone + non-EO dataset)

Source: `notebooks/kaggle_pretrained_vision.py` on a free GPU (Colab T4), 3 seeds each. Same pipeline as `scripts/track_c_depth.py`. This closes two reviewer objections — **and reports an honest refinement on the second.**


## Per-config (clean + the single most-degraded condition)

| dataset | backbone | clean acc | clean ECE (raw→T) | worst condition | acc | ECE raw→T | confident-error | peak conf-err |
|---|---|---|---|---|---|---|---|---|
| eurosat | scratch | 0.956 (chance 0.100) | 0.017→0.010 | noise=0.25 | 0.102 | 0.873 | 0.838 | 0.898 |
| eurosat | resnet50 | 0.975 (chance 0.100) | 0.009→0.008 | noise=0.5 | 0.093 | 0.617 | 0.436 | 0.436 |
| resisc45 | scratch | 0.704 (chance 0.022) | 0.096→0.025 | noise=0.5 | 0.021 | 0.900 | 0.733 | 0.733 |
| resisc45 | resnet50 | 0.863 (chance 0.022) | 0.019→0.019 | noise=0.5 | 0.023 | 0.455 | 0.165 | 0.165 |
| cifar10 | scratch | 0.724 (chance 0.100) | 0.019→0.021 | noise=0.5 | 0.113 | 0.408 | 0.073 | 0.352 |
| cifar10 | resnet50 | 0.932 (chance 0.100) | 0.010→0.013 | noise=0.5 | 0.097 | 0.284 | 0.000 | 0.089 |

## Verdicts

**(1) Small-from-scratch-model artifact? — NO (objection answered).** The ImageNet-pretrained ResNet-50 (clean acc 0.975 EuroSAT, 0.863 RESISC45) is still **confidently blind** under severe corruption: accuracy falls toward chance while ECE and the confident-error rate stay high (peak conf-err 0.44 / 0.16), and a clean-fit temperature does not recover it (ECE raw→T rises, not falls). So the phenomenon is a property of task+degradation, not of a tiny model.

- *Nuance (kept):* the pretrained model is **less** confidently blind than the from-scratch one (EuroSAT peak conf-err 0.90 scratch vs 0.44 pretrained) — a stronger backbone **reduces but does not eliminate** it, consistent with the distribution-shift calibration literature.

**(2) Earth-observation-specific? — generalizes in its weak form, with an honest twist.** On **CIFAR-10 (natural images, non-EO)** the pretrained ResNet-50 (clean 0.932) still has calibration **break under shift** (severe-condition ECE up to ~0.46), so miscalibration-under-degradation is not EO-specific. BUT its **confident-error rate stays low at severe levels (peak 0.09, ~0 at the most severe)** — under heavy corruption it becomes **under-confident** rather than confidently wrong. So the *dangerous* confidently-blind *direction* is, in this setup, clearer on EO than on CIFAR-10. We report this rather than flatten it into 'reproduces everywhere'.


**(3) Temperature scaling still fails under shift** wherever a real corruption set exists (EuroSAT-C / RESISC45-C): ECE after a clean-fit temperature is ≥ the raw ECE at the worst corruption — the cheap fix does not survive distribution shift, now confirmed on the pretrained backbone.


> Honest scope: 3 seeds, img sizes 32–64, 8-epoch fine-tune; CIFAR uses synthetic degradation axes (real CIFAR-10-C not attached). GPU removes the small-model objection and adds a second domain; it does not change the CPU results, which were already real and seeded.
