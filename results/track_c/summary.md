# Track C (A3) — Remote-Sensing Vision Reliability: results

EuroSAT RGB, small CNN from scratch. Seeds: [0, 1, 2]; epochs 8; train subsample 5000.

**Clean test accuracy: 0.788 ± 0.044** (ceiling for the degradation curves).

Absolute accuracy is modest by design (tiny from-scratch CNN, no pretraining). The finding is the *shape* of degradation and whether confidence stays honest.


## Axis: `cloud`

| level | accuracy | ECE | conf-err (≥0.9) | AURC | sel-acc@80% |
|---|---|---|---|---|---|
| 0.0 | 0.788 ± 0.044 | 0.065 | 0.025 | 0.074 | 0.863 |
| 0.1 | 0.485 ± 0.071 | 0.149 | 0.159 | 0.343 | 0.528 |
| 0.25 | 0.258 ± 0.117 | 0.419 | 0.441 | 0.578 | 0.281 |
| 0.5 | 0.130 ± 0.070 | 0.654 | 0.688 | 0.710 | 0.149 |
| 0.7 | 0.092 ± 0.011 | 0.775 | 0.801 | 0.808 | 0.107 |

## Axis: `resolution`

| level | accuracy | ECE | conf-err (≥0.9) | AURC | sel-acc@80% |
|---|---|---|---|---|---|
| 1 | 0.788 ± 0.044 | 0.065 | 0.025 | 0.074 | 0.863 |
| 2 | 0.686 ± 0.072 | 0.054 | 0.059 | 0.140 | 0.764 |
| 4 | 0.558 ± 0.048 | 0.102 | 0.146 | 0.240 | 0.633 |
| 8 | 0.365 ± 0.088 | 0.344 | 0.342 | 0.429 | 0.404 |

## Axis: `band_dropout`

| level | accuracy | ECE | conf-err (≥0.9) | AURC | sel-acc@80% |
|---|---|---|---|---|---|
| 0 | 0.788 ± 0.044 | 0.065 | 0.025 | 0.074 | 0.863 |
| 1 | 0.170 ± 0.061 | 0.726 | 0.799 | 0.707 | 0.192 |
| 2 | 0.126 ± 0.029 | 0.819 | 0.889 | 0.920 | 0.081 |

## Axis: `noise`

| level | accuracy | ECE | conf-err (≥0.9) | AURC | sel-acc@80% |
|---|---|---|---|---|---|
| 0.0 | 0.788 ± 0.044 | 0.065 | 0.025 | 0.074 | 0.863 |
| 0.1 | 0.122 ± 0.009 | 0.859 | 0.888 | 0.921 | 0.105 |
| 0.25 | 0.090 ± 0.017 | 0.883 | 0.914 | 0.943 | 0.089 |
| 0.5 | 0.080 ± 0.034 | 0.893 | 0.921 | 0.940 | 0.080 |

## Reading the metrics

- **accuracy**: top-1 on the degraded test set (mean ± 95% CI over seeds).
- **ECE**: expected calibration error — gap between confidence and correctness.
- **conf-err**: of predictions made with ≥0.9 confidence, the fraction that are wrong (the 'confidently blind' rate; the vision analog of fabrication in Track E).
- **AURC**: area under the risk–coverage curve (lower = confidence ranks errors better).
- **sel-acc@80%**: accuracy if the model abstains on its least-confident 20% (does letting it say 'I can't tell' recover reliability?).

Caveat: one dataset, one architecture, CPU-small, synthetic (not physically-modeled) degradations. This is a diagnostic on EuroSAT, not a universal remote-sensing claim.
