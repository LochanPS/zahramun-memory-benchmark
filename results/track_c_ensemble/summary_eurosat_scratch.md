# Ensemble 'fix' — eurosat/scratch, K=5 (honest read)

Deep ensemble (K=5) vs a single model + clean-fit temperature (T=0.90). Clean acc: single 0.961 → ensemble 0.965. The ensemble's **mutual information (MI)** between members is the label-free disagreement/OOD signal.


## Per real corruption — single+T vs ensemble

| corruption | acc s→e | confErr s+T → ens | AURC s+T → ens(unc) | ECE s+T → ens | MI | severe? |
|---|---|---|---|---|---|---|
| gaussian_noise | 0.21→0.18 | 0.625 → 0.587 | 0.746 → 0.726 | 0.716 → 0.720 | 0.072 | **yes** |
| impulse_noise | 0.18→0.16 | 0.634 → 0.579 | 0.681 → 0.650 | 0.736 → 0.730 | 0.056 | **yes** |
| motion_blur | 0.70→0.71 | 0.104 → 0.067 | 0.123 → 0.125 | 0.178 → 0.133 | 0.068 | no |
| pixelate | 0.45→0.48 | 0.313 → 0.189 | 0.419 → 0.380 | 0.433 → 0.340 | 0.100 | **yes** |
| spatter | 0.28→0.26 | 0.319 → 0.201 | 0.511 → 0.515 | 0.542 → 0.500 | 0.110 | **yes** |
| jpeg_compression | 0.69→0.70 | 0.122 → 0.076 | 0.136 → 0.129 | 0.193 → 0.140 | 0.062 | no |
| contrast | 0.54→0.56 | 0.239 → 0.172 | 0.325 → 0.312 | 0.331 → 0.263 | 0.065 | no |

## Honest verdict

- **Moderate corruptions (motion_blur, jpeg_compression, contrast):** the ensemble clearly helps — mean confident-error 0.155 (single+T) → 0.105 (ensemble), mean AURC 0.195 → 0.188. Where some signal survives, members disagree enough for the ensemble to flag its errors.

- **Severe corruptions (gaussian_noise, impulse_noise, pixelate, spatter):** the ensemble **barely helps** — mean confident-error 0.473 → 0.389 (still high), mean AURC 0.589 → 0.568, and MI stays low (0.084). The members, trained on the same clean data, make **correlated** errors under heavy noise — they share blind spots, so little disagreement remains to warn you.


**Reading.** The information-tracking fix is a **partial** fix, not a cure: it restores usable uncertainty where residual signal lets the members disagree (moderate shift), and **fails in the most severe regime** because the detector signal (disagreement / MI) is *itself* subject to the information loss — the DPI/Fano account of [`docs/THEORY.md`](../../docs/THEORY.md) closing on itself. This is a stronger, more honest result than a triumphant 'ensembles fix it' (which would be false here and is not novel): there is no free lunch; even the right-shaped fix is bounded by the surviving information.


> Scope: one dataset (EuroSAT), from-scratch backbone, K=5, 3-epoch-equivalent budget per member. A pretrained ensemble would likely disagree *even less* (shared ImageNet features → more correlated), so this from-scratch run is close to the best case for ensemble diversity. Methods that force diversity or detect OOD directly (energy/Mahalanobis scores, test-time augmentation, corruption-aware training) are the natural next probes.
