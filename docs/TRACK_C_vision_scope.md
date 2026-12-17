# Track C — Remote-Sensing Vision Reliability (A3)

**Status:** scoping (2026-12-17). Realizes the long-planned Track C (vision), framed
as research direction **A3: Robust Visual Intelligence for Remote Sensing**.

## One-line thesis

The same reliability-under-degradation methodology used for control (Track B, RL
POMDP vs Bayes-optimal) and language (Track E, RAG under degraded retrieval), now
applied to **vision**: when a satellite land-cover classifier's input is degraded,
how does accuracy fall — and does the model *know* it is degraded (calibration /
selective abstention), or stay confidently wrong?

This gives the portfolio a third modality and lets us claim the *same phenomenon*
across control, language, and vision — a cross-modal reliability study, not three
unrelated projects.

## Research question

> Under systematic, realistic perception degradation of Sentinel-2 imagery, (a) how
> steeply does classification accuracy degrade per axis, and (b) is the model's
> *confidence* informative about when it has gone blind?

Part (b) is the differentiator and directly transfers the Track E calibration
finding (a model can be accurate yet badly calibrated; a cheap mechanism can fix
honesty). Here the "cheap mechanism" is a confidence threshold for abstention.

## Dataset

**EuroSAT (RGB)** — Sentinel-2, 27,000 images, 64×64 px, 10 land-use classes
(annual crop, forest, herbaceous veg, highway, industrial, pasture, permanent crop,
residential, river, sea/lake). Standard, small, CPU-trainable. We subsample the
train split (~5k images) to keep runs cheap; eval on a held-out split.

**Source (confirmed 2026-12-17):** HF mirror `tanganke/eurosat` — train (21.6k) +
test (2.7k) as parquet, images as uint8 RGB 64×64, 10 balanced classes. Decodes in
pure torch/PIL (pandas + pyarrow + Pillow); no TensorFlow. **Bonus:** the mirror also
ships *ready-made corruption variants* (gaussian_noise, impulse_noise, motion_blur,
pixelate, spatter, jpeg_compression, contrast) — an EuroSAT-C style benchmark we can
use directly alongside our own synthetic cloud/resolution/band-dropout axes.

Caveat to state up front: one dataset, one sensor, one resolution. Findings are a
*diagnostic* on this benchmark, not a universal claim about remote sensing.

## Model

Small CNN trained **from scratch** — 3 conv blocks + global pool + linear head
(~0.3M params). No pretrained weights on purpose: (1) `download.pytorch.org` is
blocked by the proxy, and (2) from-scratch is honest and cheap at 64×64. Absolute
accuracy will be modest (expect ~0.85–0.9 clean from a small CNN); the study is
about the *shape* of degradation curves and calibration, not leaderboard accuracy.

## Degradation axes (the "knobs", mirroring Track E)

Applied at **eval time** to a clean-trained model (train-clean / test-degraded =
robustness). Optional second arm: train-time augmentation = the "mitigation".

| Axis | What it simulates | Levels |
|---|---|---|
| `cloud` | opaque/translucent patch occlusion | fraction 0, 0.1, 0.25, 0.5, 0.7 |
| `resolution` | downsample→upsample (detail loss) | factor 1, 2, 4, 8 |
| `band_dropout` | sensor/channel failure | 0, 1, 2 channels zeroed |
| `noise` | sensor/atmospheric noise | Gaussian σ 0, 0.1, 0.25, 0.5 |

## Ceilings & baselines (mirroring Bayes-optimal + oracle/closed-book)

- **Ceiling:** clean-input accuracy.
- **Floor:** majority-class / random.
- **Mitigation arm (optional):** train-time-degradation-augmented model, analogous
  to the abstention-prompt arm in Track E.

## Reliability / calibration metrics (the transfer of the Track E result)

- Accuracy-vs-degradation curve per axis, with **seed CIs** and image-level bootstrap
  (same statistical treatment as Track B/E).
- **ECE** (expected calibration error) and confidence-vs-correct at each level.
- **Selective prediction / risk–coverage:** allow abstention when max-softmax < τ.
  Does letting the model say "I can't tell" recover reliability as cloud cover rises?
  This is the vision analog of Track E's abstention finding.
- **Confident-error rate** under heavy degradation = the "fabrication" analog
  (confidently wrong when the evidence is destroyed).

## Honest-reporting plan

Report absolute accuracy plainly (it will be modest). Lead with degradation-curve
*shape* and calibration. CIs over seeds, image bootstrap for headline deltas.
Document explicitly: single dataset, single architecture, CPU-small, synthetic
(not physically-modeled) degradations.

## Compute budget

Small CNN on a ~5k EuroSAT subsample, a few epochs ≈ minutes/seed on this 4-core CPU
box. Degradation eval is forward-pass only (cheap). Full sweep (4 axes × ~5 levels ×
N seeds) is small relative to the RL sweeps. Fits the cost-sensitive constraint.

## Deliverables

- `scripts/track_c_vision.py` — load+subsample EuroSAT, train small CNN, apply the
  four degradation axes, compute accuracy + ECE + risk–coverage, write figures.
- `results/track_c/` — degradation curves, calibration plot, risk–coverage plot,
  `summary.md`.
- A Track C section in `docs/` and a 4th pillar on the live site.

## Feasibility status — RESOLVED (2026-12-17)

**A3 is feasible.** Full data path confirmed end-to-end: downloaded the EuroSAT test
parquet (9.1 MB) and decoded 2,700 RGB 64×64 images across 10 balanced classes in
pure torch/PIL.

Network: `huggingface.co` and HF's CDN/LFS hosts (`us.aws.cdn.hf.co`,
`cdn-lfs.huggingface.co`, `cdn-lfs-us-1.huggingface.co`, `cas-bridge.xethub.hf.co`)
are now allowed on the Default environment. (The TFDS-via-GCS fallback is no longer
needed.)

Data deps: `pyarrow`, `pandas`, `pillow` (installed). Model/eval use existing torch.
