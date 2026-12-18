# Track C depth pass (A3) — results (resisc45, 45 classes)

Small from-scratch **ResNet** + geometric augmentation, 20 epochs, train 15000, seeds [0, 1, 2]. Dataset: **resisc45**.

**Clean test accuracy: 0.727 ± 0.005** (chance floor = 0.022 for 45 classes).


**Confidently-blind check (data-driven):** clean ECE 0.072; under the worst degradation, ECE rises to 0.960 and the confident-error rate (≥0.9) to 0.988. High values here mean the confidently-blind pattern observed with the 1-block CNN persists with this stronger backbone (i.e. it is a property of the task+degradation, not the small model).


## Temperature scaling (B4): fixes clean, fails under shift

- Fitted temperature T = 0.80 on a held-out *clean* val split.
- Clean ECE: 0.072 (raw) → 0.018 (scaled). Temperature scaling works in-distribution.
- But on real corruptions it does not recover: e.g. `pixelate` ECE 0.534 (raw) → 0.599 (scaled). A single clean-fit temperature cannot fix overconfidence under distribution shift — the kept negative result, and the vision analog of Track E's model-dependent mitigation.


## RESISC45-C real corruptions (B3)

| corruption | accuracy | ECE (raw) | ECE (+temp) | conf-err |
|---|---|---|---|---|
| gaussian_noise | 0.707 ± 0.007 | 0.084 | 0.029 | 0.013 |
| impulse_noise | 0.653 ± 0.019 | 0.066 | 0.022 | 0.016 |
| motion_blur | 0.713 ± 0.007 | 0.065 | 0.022 | 0.013 |
| pixelate | 0.154 ± 0.009 | 0.534 | 0.599 | 0.797 |
| spatter | 0.674 ± 0.012 | 0.065 | 0.024 | 0.018 |
| jpeg_compression | 0.725 ± 0.006 | 0.083 | 0.024 | 0.016 |
| contrast | 0.352 ± 0.015 | 0.153 | 0.234 | 0.110 |

Mean accuracy across real corruptions: **0.568** vs clean 0.727 (mean corruption gap 0.159).


## Synthetic degradation axes (raw)


### `cloud`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0.0 | 0.727 ± 0.005 | 0.072 | 0.014 |
| 0.1 | 0.567 ± 0.026 | 0.044 | 0.029 |
| 0.25 | 0.305 ± 0.036 | 0.162 | 0.141 |
| 0.5 | 0.075 ± 0.009 | 0.578 | 0.767 |
| 0.7 | 0.037 ± 0.004 | 0.771 | 0.955 |

### `resolution`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 1 | 0.727 ± 0.005 | 0.072 | 0.014 |
| 2 | 0.571 ± 0.030 | 0.033 | 0.039 |
| 4 | 0.247 ± 0.012 | 0.298 | 0.256 |
| 8 | 0.128 ± 0.005 | 0.447 | 0.485 |

### `band_dropout`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0 | 0.727 ± 0.005 | 0.072 | 0.014 |
| 1 | 0.040 ± 0.011 | 0.646 | 0.972 |
| 2 | 0.020 ± 0.006 | 0.813 | 0.987 |

### `noise`
| level | accuracy | ECE | conf-err |
|---|---|---|---|
| 0.0 | 0.727 ± 0.005 | 0.072 | 0.014 |
| 0.1 | 0.053 ± 0.016 | 0.413 | 0.420 |
| 0.25 | 0.019 ± 0.002 | 0.861 | 0.988 |
| 0.5 | 0.018 ± 0.000 | 0.960 | 0.982 |

## Per-class (B6)

Classes by accuracy drop under cloud=0.25 (largest first):

| class | clean | cloud=0.25 | drop |
|---|---|---|---|
| forest | 0.937 | 0.009 | 0.928 |
| meadow | 0.891 | 0.000 | 0.891 |
| golf course | 0.864 | 0.008 | 0.856 |
| mountain | 0.833 | 0.019 | 0.814 |
| terrace | 0.857 | 0.048 | 0.810 |
| circular farmland | 0.856 | 0.122 | 0.733 |
| dense residential | 0.882 | 0.215 | 0.667 |
| baseball diamond | 0.746 | 0.119 | 0.627 |
| wetland | 0.631 | 0.018 | 0.613 |
| medium residential | 0.615 | 0.010 | 0.604 |
| river | 0.648 | 0.080 | 0.568 |
| airport | 0.612 | 0.060 | 0.552 |
| beach | 0.804 | 0.259 | 0.545 |
| railway station | 0.606 | 0.067 | 0.539 |
| rectangular farmland | 0.579 | 0.041 | 0.538 |
| chaparral | 0.964 | 0.428 | 0.536 |
| sea ice | 0.961 | 0.428 | 0.533 |
| freeway | 0.661 | 0.135 | 0.526 |
| commercial area | 0.643 | 0.117 | 0.526 |
| cloud | 0.938 | 0.418 | 0.520 |
| railway | 0.702 | 0.202 | 0.500 |
| runway | 0.698 | 0.201 | 0.497 |
| tennis court | 0.615 | 0.121 | 0.494 |
| ground track field | 0.640 | 0.177 | 0.462 |
| bridge | 0.770 | 0.321 | 0.448 |
| sparse residential | 0.729 | 0.281 | 0.448 |
| roundabout | 0.497 | 0.067 | 0.430 |
| thermal power station | 0.609 | 0.240 | 0.370 |
| desert | 0.858 | 0.490 | 0.368 |
| overpass | 0.608 | 0.243 | 0.365 |
| intersection | 0.653 | 0.389 | 0.264 |
| church | 0.584 | 0.324 | 0.260 |
| lake | 0.733 | 0.497 | 0.236 |
| stadium | 0.556 | 0.351 | 0.205 |
| industrial area | 0.783 | 0.586 | 0.197 |
| island | 0.780 | 0.589 | 0.190 |
| basketball court | 0.538 | 0.357 | 0.181 |
| ship | 0.617 | 0.439 | 0.178 |
| palace | 0.269 | 0.194 | 0.075 |
| harbor | 0.844 | 0.782 | 0.061 |
| snowberg | 0.928 | 0.883 | 0.045 |
| parking lot | 0.780 | 0.768 | 0.012 |
| storage tank | 0.690 | 0.695 | -0.006 |
| mobile home park | 0.838 | 0.904 | -0.066 |
| airplane | 0.799 | 0.989 | -0.190 |

Caveat: single dataset (resisc45), from-scratch/CPU-small, synthetic axes are proxies (RESISC45-C corruptions are standard but still not radiative-transfer physics). Diagnostic, not a remote-sensing SOTA claim.
