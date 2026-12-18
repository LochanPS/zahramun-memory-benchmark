# GPU replication notebook — pretrained backbone + non-EO dataset

`kaggle_pretrained_vision.py` runs the Track C reliability pipeline on a **free GPU**
to close the two objections a reviewer would raise about the CPU results:

| objection | what this answers it with |
|---|---|
| "maybe it's a small from-scratch model artifact" | an **ImageNet-pretrained ResNet-50** (not just the tiny CNN) |
| "maybe it's specific to Earth-observation imagery" | **CIFAR-10**, a natural-image dataset, run through the identical pipeline |

It emits `summary_<dataset>_<backbone>.json` in the **same schema** as
`scripts/track_c_depth.py`, so the results fold straight into
`scripts/crossmodal_law.py` with no reshaping.

## Run it on Kaggle (free T4 GPU, ~20–40 min)

1. kaggle.com → **Create → New Notebook**.
2. Right panel → **Session options**: **Accelerator = GPU T4 ×1**, **Internet = On**.
3. In the first cell:
   ```
   !pip -q install timm
   ```
4. Add `kaggle_pretrained_vision.py` (drag it in, or paste its contents into a cell),
   then run:
   ```
   !python kaggle_pretrained_vision.py
   ```
   (or paste the file into a cell and call `main()`).
5. When it finishes, open the **right panel → Output**, download every
   `summary_*.json` (and anything else there), and send them back here.

Colab works the same way (Runtime → GPU; `!pip install timm`).

## What it produces

Six JSONs by default — `{eurosat, resisc45, cifar10} × {scratch, resnet50}` — each
with clean accuracy, the four degradation axes, real corruptions (EuroSAT-C /
RESISC45-C; CIFAR uses synthetic axes unless you add real CIFAR-10-C), and
temperature-scaling before/after. That is enough to check, on a pretrained backbone
and on a non-EO dataset, whether the **confidently-blind + temperature-scaling-fails-
under-shift** pattern reproduces.

## Honest notes

- GPU does **not** make the finding "more true" — the CPU results are already real,
  seeded, and CI'd. GPU only removes the small-model objection and makes a pretrained
  backbone + a second domain affordable.
- The `scratch` path uses a simplified fixed normalization, so its numbers are a
  *replication*, not bit-identical to the repo's CPU run; the **pretrained** and
  **CIFAR** results are the new evidence.
- **Real CIFAR-10-C** (the Hendrycks corruption set) is optional: add the public
  Kaggle dataset and set `CIFAR10C_DIR` at the top of the script. Without it, CIFAR
  uses the same four synthetic axes as the other datasets — still a valid non-EO test.
- Config knobs (datasets, backbones, seeds, epochs, subsample) are at the top of the
  script. Defaults are tuned to finish inside one free Kaggle GPU session.
