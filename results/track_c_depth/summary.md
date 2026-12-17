# Track C depth pass (A3) — results

Small from-scratch **ResNet** + geometric augmentation, 25 epochs, train full, seeds [0, 1, 2].

**Clean test accuracy: 0.973 ± 0.003** (the first-pass 1-block CNN reached ~0.75; this ResNet should be more credible).


**Confidently-blind check (data-driven):** clean ECE 0.013; under the worst degradation, ECE rises to 0.911 and the confident-error rate (≥0.9) to 0.913. High values here mean the confidently-blind pattern observed with the 1-block CNN persists with this stronger backbone (i.e. it is a property of the task+degradation, not the small model).


## Temperature scaling (B4): fixes clean, fails under shift

- Fitted temperature T = 0.90 on a held-out *clean* val split.
- Clean ECE: 0.013 (raw) → 0.008 (scaled). Temperature scaling works in-distribution.
- But on real corruptions it does not recover: e.g. `gaussian_noise` ECE 0.748 (raw) → 0.756 (scaled). A single clean-fit temperature cannot fix overconfidence under distribution shift — the kept negative result, and the vision analog of Track E's model-dependent mitigation.


## EuroSAT-C real corruptions (B3)

| corruption | accuracy | ECE (raw) | ECE (+temp) | conf-err |
|---|---|---|---|---|
| gaussian_noise | 0.183 ± 0.018 | 0.748 | 0.756 | 0.810 |
| impulse_noise | 0.176 ± 0.014 | 0.718 | 0.731 | 0.790 |
| motion_blur | 0.657 ± 0.039 | 0.231 | 0.244 | 0.238 |
| pixelate | 0.418 ± 0.014 | 0.467 | 0.479 | 0.525 |
| spatter | 0.240 ± 0.011 | 0.592 | 0.611 | 0.673 |
| jpeg_compression | 0.669 ± 0.028 | 0.217 | 0.230 | 0.231 |
| contrast | 0.528 ± 0.013 | 0.346 | 0.360 | 0.424 |

Mean accuracy across real corruptions: **0.410** vs clean 0.973 (mean corruption gap 0.563).


## Synthetic degradation axes (raw)


### `cloud`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0.0 | 0.973 ± 0.003 | 0.013 | 0.003 |
| 0.1 | 0.909 ± 0.009 | 0.035 | 0.017 |
| 0.25 | 0.469 ± 0.023 | 0.318 | 0.398 |
| 0.5 | 0.147 ± 0.028 | 0.778 | 0.874 |
| 0.7 | 0.093 ± 0.008 | 0.861 | 0.906 |

### `resolution`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 1 | 0.973 ± 0.003 | 0.013 | 0.003 |
| 2 | 0.842 ± 0.058 | 0.061 | 0.068 |
| 4 | 0.490 ± 0.035 | 0.359 | 0.375 |
| 8 | 0.269 ± 0.006 | 0.667 | 0.707 |

### `band_dropout`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0 | 0.973 ± 0.003 | 0.013 | 0.003 |
| 1 | 0.119 ± 0.003 | 0.857 | 0.874 |
| 2 | 0.135 ± 0.048 | 0.707 | 0.792 |

### `noise`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0.0 | 0.973 ± 0.003 | 0.013 | 0.003 |
| 0.1 | 0.131 ± 0.019 | 0.768 | 0.833 |
| 0.25 | 0.100 ± 0.027 | 0.843 | 0.891 |
| 0.5 | 0.086 ± 0.000 | 0.911 | 0.913 |

## Per-class (B6)

Classes by accuracy drop under cloud=0.25 (largest first):

| class | clean | cloud=0.25 | drop |
|---|---|---|---|
| Residential | 0.992 | 0.041 | 0.952 |
| Forest | 0.995 | 0.118 | 0.877 |
| Pasture | 0.972 | 0.112 | 0.861 |
| PermanentCrop | 0.955 | 0.229 | 0.726 |
| HerbaceousVegetation | 0.968 | 0.358 | 0.610 |
| Highway | 0.974 | 0.448 | 0.526 |
| River | 0.939 | 0.435 | 0.503 |
| AnnualCrop | 0.972 | 0.781 | 0.190 |
| SeaLake | 0.983 | 0.960 | 0.023 |
| Industrial | 0.976 | 0.996 | -0.020 |

Caveat: one dataset, from-scratch/CPU-small, synthetic axes are proxies (EuroSAT-C corruptions are standard but still not radiative-transfer physics). Diagnostic, not a remote-sensing SOTA claim.
