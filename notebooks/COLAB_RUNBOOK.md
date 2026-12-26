# Colab / Kaggle run kit — the two compute jobs this container can't do

This container has no GPU and can't install torch (the CPU-wheel host is proxy-blocked),
so two high-value pieces are blocked here but trivial on a free Colab/Kaggle GPU (both
ship torch). Running these closes the three biggest remaining objections in
[`docs/LIMITATIONS.md`](../docs/LIMITATIONS.md).

| job | what it delivers | kills which limitation | runtime | status |
|---|---|---|---|---|
| **A · RL confidence leg** | the 3rd modality in the headline Panel B (policy entropy as the RL "confidence") | §3 "RL is a half-leg" | ~5–10 min (CPU-fine) | ✅ **DONE** (3 seeds, integrated — win 0.92→0.70 while commitment rises 0.60→0.71) |
| **B · pretrained vision** | confident-blindness on a pretrained ResNet-50 **and** on CIFAR-10 (non-EO) | §5 "small from-scratch model" + §6 "EO-only" | ~20–40 min (T4 GPU) | ⬜ **the remaining job** |

> **Task A is already complete** — the RL confidence leg was run and folded into the
> cross-modal law (`results/track_b_confidence/`). You only need **Task B** below. The
> Task A steps are kept for reproducibility; re-run only to add seeds or mechanisms.

Branch for everything: **`claude/festive-fermat-rg0ooj`**. Repo:
`github.com/LochanPS/zahramun-memory-benchmark`.

---

## Start here · damage-aware confidence (the confirmation run)

Runtime → Change runtime type → **T4 GPU**. Run each cell in order. Models are saved to your Google
Drive, so if Colab disconnects, run the same cells again and it continues.

```python
from google.colab import drive; drive.mount('/content/drive')
```

```python
!git clone -b claude/festive-fermat-rg0ooj https://github.com/LochanPS/zahramun-memory-benchmark
%cd zahramun-memory-benchmark
```

```python
!python notebooks/colab_damage_aware.py --dataset resisc45 --backbone resnet50 --ckpt /content/drive/MyDrive/zahramun_ckpt --out /content/drive/MyDrive/zahramun_results
```

Send back `resisc45_resnet50.json` and `resisc45_resnet50.md` from the `zahramun_results` Drive folder.
The rules for reading them are in `docs/RESEARCH_PLAN.md`.

---

## 0 · Setup cell (run first, on Colab or Kaggle)

On **Colab**: Runtime → Change runtime type → **GPU** (T4). On **Kaggle**: Session
options → Accelerator **GPU T4 ×1**, Internet **On**.

```bash
# If the repo is private, put a GitHub token in the URL:
#   https://<YOUR_PAT>@github.com/LochanPS/zahramun-memory-benchmark.git
!git clone --branch claude/festive-fermat-rg0ooj --depth 1 \
    https://github.com/LochanPS/zahramun-memory-benchmark.git
%cd zahramun-memory-benchmark
!pip -q install gymnasium "stable-baselines3>=2.3" "sb3-contrib>=2.3" timm
```

---

## A · RL confidence leg  (completes the headline Panel B)

This trains one frame-stack PPO agent on the **clean** beacon, then evaluates it under
rising observation noise, logging the policy's action-distribution entropy as the RL
confidence signal. torch is already present on Colab/Kaggle, which is the only reason
it can't run in the research container.

```bash
!PYTHONPATH=. python scripts/rl_confidence.py --timesteps 200000 --episodes 100
```

**Outputs** → `results/track_b_confidence/summary.json`, `confidence.png`, `summary.md`.

**What "going well" looks like** (watch the printed lines, one per noise level):
- `intensity=0.0` **win ≳ 0.85** — the agent actually learned (if it's near 0.2, the
  training didn't take; re-run with `--timesteps 400000`).
- As intensity rises, **win / competence fall** (expected — the input is degrading).
- The telling column is **commitment**: if `commit_on_loss` stays high (≈0.6–1.0) while
  competence falls, that's the RL face of confident blindness (keeps acting decisively
  while failing). If commitment drops as competence falls, the policy hedges. **Either
  result is real and publishable** — we report what it does.

---

## B · pretrained vision  (kills the small-model + EO-only objections)

```bash
!PYTHONPATH=. python notebooks/kaggle_pretrained_vision.py
```

Config knobs are at the top of that file (`DATASETS`, `BACKBONES`, `SEEDS`, `EPOCHS`,
`SUBSAMPLE`). Defaults = `{eurosat, resisc45, cifar10} × {scratch, resnet50}`, tuned to
finish in one free GPU session. To go faster for a first look, edit the top to
`DATASETS=["cifar10"]`, `BACKBONES=["resnet50"]`, `SEEDS=[0]`.

**Outputs** → `summary_<dataset>_<backbone>.json` (+ a couple of PNGs) in
`/kaggle/working` (Kaggle) or the repo dir (Colab).

**What "going well" looks like:**
- **Clean accuracy high** on the pretrained net: EuroSAT/RESISC45 resnet50 **> 0.95**,
  CIFAR-10 resnet50 **> 0.85**. (If clean acc is near chance, something's off — tell me.)
- Under **severe** corruption, accuracy collapses **but** ECE and the confident-error
  rate climb toward ~0.8–0.9 — i.e. the pretrained, non-EO model is *also* confidently
  blind. That's the objection-killer.
- **Temperature scaling** (`ece_T` vs `ece_raw`): fixes clean ECE, barely helps (or
  worsens) under severe shift — same negative result as the CPU run.

If even one `(dataset, backbone)` shows that shape, the small-model / EO-only objections
are answered. If the pretrained model does NOT go confidently blind, that's an important
honest negative — send it either way.

---

## C · the "fix that works" — deep ensemble (the capstone)

This is the one that turns the project from *"here's a problem + why the easy fix fails"*
into *"...and here's a fix that works."* It trains K=5 models and uses their
**disagreement** (mutual information) as a label-free uncertainty signal, then checks
whether that restores usable uncertainty under corruption where a single temperature
could not.

```bash
!PYTHONPATH=. python notebooks/colab_ensemble_fix.py
```

Defaults: EuroSAT, from-scratch backbone, K=5 (~15–30 min on a T4). Config at the top
(`DATASETS`, `BACKBONE`, `K`). **Outputs** → `results/track_c_ensemble/summary_*.json`
+ `ensemble_*.png`.

**What "going well" looks like:** the script prints a `[VERDICT ...]` line over the
severe corruptions — positive `ΔAURC`/`ΔconfErr`/`ΔECE` means the ensemble beats
single+temperature, and it declares **FIX WORKS** if ΔAURC > 0.02. Watch for the
ensemble's **MI rising with severity** (it knows it's out-of-distribution) while the
single model's confidence stays flat. An **honest negative** (ensemble doesn't beat
single+T — e.g. if the members make correlated errors) is a real result too; send it
either way.

## D · RAG at scale + a self-consistency fix (escapes the API caps)

Runs an **open LLM locally on the GPU** (no API keys, no rate caps) on n=200 SQuAD
items, and tests the RAG analog of the ensemble fix: **self-consistency** — sample the
model K times and abstain when the answers disagree. The sharp question: when it
fabricates on an unanswerable question, do its samples *agree* (confidently blind, like
vision's severe regime) or *disagree* (so a self-consistency gate can catch it)?

```python
# after the clone/%cd cell:
!pip -q install "transformers>=4.44" accelerate
!PYTHONPATH=. python notebooks/colab_rag_selfconsistency.py
```

Default: `Qwen/Qwen2.5-3B-Instruct` (ungated, fits a free T4), n=200, K=5 (~10–25 min).
**Outputs** → `results/track_e_selfconsistency/summary.json`.

**What "going well" looks like:** the `[VERDICT]` line reports unanswerable fabrication
greedy → self-consistency, the answerable-accuracy cost, and how much the samples agree
*on the fabrications*. **SELF-CONSISTENCY FIX WORKS** if it cuts fabrication >0.1 with
<0.1 accuracy cost; **CONFIDENTLY BLIND (RAG)** if the model fabricates *consistently*
(samples agree >0.7) so the fix can't catch it — either is a real, publishable result.

## E · the affirmative fix — RAG external-grounding verifier (workshop capstone)

The positive counterpart to Task D: where internal self-consistency *failed*, an
**external** NLI verifier (independent of the generator) checks whether the answer is
entailed by the passage and abstains if not. It tests three conditions — and, following
the literature (GRAB-RAG), its own failure mode:

- **answerable** → verifier should keep correct answers;
- **unanswerable** → ungrounded fabrication, verifier should **abstain** (the fix works
  where self-consistency couldn't);
- **stale/collusion** → a passage *states* a plausible wrong answer, so the verifier is
  **fooled** (entailment is high) — the honest limit of external grounding.

```python
# after the clone/%cd cell:
!pip -q install "transformers>=4.44" accelerate sentencepiece
!PYTHONPATH=. python notebooks/colab_rag_verifier.py
```

Default: generator `Qwen2.5-3B-Instruct`, verifier `DeBERTa-v3-base-mnli-fever-anli`,
n=200, K=3 (~20–40 min). **Outputs** → `results/track_e_verifier/summary.json`.

**What "going well" looks like:** the `[VERDICT]` reports the verifier-as-detector AUROC
(entailment vs correctness), the unanswerable fabrication drop (greedy → self-consistency
→ verifier), the answerable-accuracy cost, and the stale/collusion case (high `wrong` +
high `entail on wrong` = fooled). The target workshop result: **EXTERNAL GROUNDING WORKS
where internal disagreement failed, but FAILS under passage/parametric collusion** — a
clean, honest, literature-aligned finding either way.

## How to get the results back to me, and how I track them

Pick whichever is easier — **both let me verify and fold the numbers into the report,
site, and the cross-modal law figure:**

**Option 1 — download & drop in chat (simplest, no tokens).**
On Kaggle: right panel → **Output** → download the `summary_*.json`, `*.png`, and
`results/track_b_confidence/*`. On Colab: the files browser (left) → download the same.
Then just attach them in this chat. I'll sanity-check the numbers, regenerate the
figures, and commit them to the branch.

**Option 2 — push from the notebook (I pull & verify myself).**
Add a final cell (needs a fine-grained GitHub PAT with *Contents: read/write* on this
repo; delete it after):

```bash
!git config user.email "you@example.com" && git config user.name "colab"
!git add -f results/track_b_confidence notebooks/summary_*.json *.png 2>/dev/null; \
 git commit -m "GPU results: RL confidence leg + pretrained vision" && \
 git push https://<YOUR_PAT>@github.com/LochanPS/zahramun-memory-benchmark.git \
   HEAD:claude/festive-fermat-rg0ooj
```
Then tell me "pushed" and I'll pull, verify, and integrate.

**On monitoring, honestly:** I can't watch your Colab/Kaggle session live — I only see
this repo and this chat. So the scripts are built to *self-report health* (the
"what-going-well-looks-like" lines above) for you to eyeball live, and they assert on
obviously-broken states. When the results reach me (Option 1 or 2), I verify them
against what the theory predicts (e.g. severe-regime confident blindness, temperature
failing under shift), flag anything that looks wrong, and integrate the good ones. If
you push intermediate results mid-way, I can pull and check those too.

---

## Not a Colab/Kaggle job (for completeness)

**command-a n=200** (the headline fabricator) is an *API* run, not GPU — it's blocked
only because the proxy's Cohere key is a trial key capped at 1000/month, exhausted at
220 calls. If you add a fresh Cohere key here (I'll open the secure form), I finish it
in this container in ~15 min; Colab won't help with it.
