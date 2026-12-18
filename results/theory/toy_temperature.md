# H2 — exact toy: confident blindness and why one temperature can't fix it

> **What this is.** A controlled Gaussian-mixture classification toy where *information loss is exact*: a known generative model lets us compute the achievable (Bayes-optimal) accuracy at every noise level, so the gap between the model and the ceiling, and the behaviour of its confidence, are measured against ground truth rather than a proxy. It is the empirical confirmation of the proposition proved in [`docs/THEORY.md`](../../docs/THEORY.md).


**Model.** k=4 classes in d=20, shared diagonal covariance; a from-scratch 64-unit MLP trained on **clean (sigma=0) data only** (6000 samples, 60 epochs). Information loss = additive Gaussian noise of std sigma on the test input, so the observation law is N(mu_y, Sigma + sigma^2 I) — an *exact* channel X -> X_tilde.


## Numbers

| sigma | Bayes ceiling | model acc | mean conf | conf-err (p>=0.9 & wrong) | ECE raw | ECE global-T | ECE oracle-T | T_sigma |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.992 | 0.989 | 0.994 | 0.006 | 0.007 | 0.003 | 0.003 | 1.77 |
| 0.25 | 0.989 | 0.987 | 0.994 | 0.005 | 0.007 | 0.002 | 0.002 | 1.77 |
| 0.50 | 0.980 | 0.977 | 0.990 | 0.011 | 0.013 | 0.005 | 0.002 | 2.01 |
| 0.75 | 0.965 | 0.958 | 0.987 | 0.025 | 0.028 | 0.018 | 0.006 | 2.50 |
| 1.00 | 0.937 | 0.916 | 0.979 | 0.058 | 0.063 | 0.048 | 0.007 | 3.26 |
| 1.50 | 0.862 | 0.827 | 0.972 | 0.141 | 0.146 | 0.128 | 0.011 | 5.29 |
| 2.00 | 0.776 | 0.735 | 0.965 | 0.229 | 0.231 | 0.210 | 0.018 | 8.00 |
| 2.50 | 0.698 | 0.664 | 0.967 | 0.308 | 0.304 | 0.281 | 0.013 | 11.00 |
| 3.00 | 0.632 | 0.601 | 0.970 | 0.379 | 0.369 | 0.349 | 0.015 | 15.40 |

Global temperature fit on a held-out **clean** validation split: **T_global = 1.64**. Chance = 0.25.


## The three legs of the proposition it confirms

**(a) Competence falls toward the shifted Bayes ceiling.** As sigma grows the achievable accuracy itself drops (clean Bayes 0.992 -> 0.632 at sigma=3.0); the clean-trained model tracks just under it (model acc 0.989 -> 0.601). The loss is *genuine information loss* (even the omniscient Bayes rule cannot avoid it), not a modelling artifact — the model is doing nearly as well as anything could.

**(b) The clean-trained model stays overconfident -> the decoupling.** Mean confidence falls far more slowly than accuracy (conf 0.994 -> 0.970 while accuracy falls to 0.601), so the **confident-error rate rises 0.006 -> 0.379**: the model commits, at >=0.9 confidence, to answers that are wrong. Confidence is read off the *shape* of the output, which stays peaked; it does not track the collapsing information content of the input.

**(c) One global temperature cannot fix it; the miscalibration is heteroscedastic.** The single clean-fit T=1.64 reduces clean ECE (0.007 -> 0.003) but leaves ECE under shift essentially unrepaired (at sigma=3.0: 0.369 raw -> 0.349 with global T, vs 0.015 achievable by the per-sigma oracle). The oracle temperature **T_sigma ranges 1.77 -> 15.40** across the grid — it is not a constant. The residual ECE left by the single global T grows with |T_sigma - T_global| (Pearson r = 0.99). A scalar is one number; the calibration the data needs is a *function of the regime*. This is the empirical face of the Jensen / convexity lower bound in `docs/THEORY.md`: the residual calibration error of any single temperature is bounded below by the spread of the per-regime optimal temperatures.


## Honest caveats

- This is a **toy chosen for exactness**, not a scale claim: its value is that every quantity (ceiling, information loss, optimal temperature) is computable from the generative model, so the mechanism is checkable rather than inferred.

- The per-sigma 'oracle' temperature is **not achievable in practice** (it is fit on the shifted data's own labels); it is shown only to prove that *no* single scalar can match what the regimes individually require.

- 'Heteroscedastic' here is demonstrated across noise regimes (sigma). The same argument applies across *inputs at fixed sigma* (points near vs far from a decision boundary need different T); the across-regime version is the cleanest to show and is sufficient for the impossibility claim.


Reproduce: `python scripts/theory_toy.py` (< ~1 min CPU, threads pinned to 4).
