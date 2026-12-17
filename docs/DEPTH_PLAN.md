# Depth Plan — "depth across the breadth"

**Created 2026-12-17.** Purpose: turn a three-modality reliability study from something
that *could* read as "a pile of demos" into something that reads as **one research
program pursued in depth, then extended outward and deepened again**. A reader should
come away certain that the author (a) went deep and rigorous on one problem, (b)
established a principled methodology there, (c) carried that exact methodology into two
more modalities, and (d) then deepened each — depth *first*, breadth *second*, and
finally depth *across* the breadth.

This document is the contract for the autonomous work that follows the currently-running
tasks. It maps every known caveat to a concrete fix, defines the ordered execution queue,
and states the honesty standards every step must meet.

---

## 1. The spine (what ties it together)

One sentence, three modalities:

> **When an intelligent system's perception or information is degraded, how far does
> performance fall, and does the system's own confidence stay trustworthy — and what
> cheap mechanism restores trustworthiness?**

- **Track B — control / RL (the deep anchor).** Beacon POMDP; memory architectures vs a
  Bayes-optimal ceiling; degradation on two axes (filtering, retention); the optimality
  gap and the retention crossover.
- **Track E — language / RAG.** Six retrieval-degradation knobs; oracle/closed-book
  ceiling & floor; real LLMs; the calibration/abstention finding (a cheap prompt restores
  honesty — but model-dependently).
- **Track C — vision / remote sensing.** EuroSAT; degradation axes; does the classifier
  know when it's blind; does a cheap mechanism restore calibrated abstention.

The connective tissue is a **shared reliability vocabulary and metric set** applied
identically wherever it can be: ceiling, floor, degradation slope, ECE, risk–coverage
(AURC), and "does a cheap mitigation recover honesty?". Making that tissue explicit is
the single highest-leverage depth move (Phase C).

---

## 2. Caveat → concrete solution map

| # | Caveat (stated honestly) | Concrete fix | Phase |
|---|---|---|---|
| C1 | Breadth can read as unconnected demos | Shared metrics module; one **cross-modal reliability figure**; a **"reliability report card"** table; a synthesis writeup that leads with the methodology | C |
| C2 | Track C is a tiny from-scratch CNN — thin for CV | Train a credible backbone (small ResNet, augmentation, more epochs) to a believable clean accuracy; show the calibration finding is **backbone-invariant** | B |
| C3 | Track C degradations are synthetic / non-physical | Evaluate on the **EuroSAT-C real corruption set** the mirror already ships (gaussian/impulse noise, motion blur, pixelate, spatter, jpeg, contrast); report mCE-style aggregates; soften cloud model to alpha-blended soft masks; label synthetic proxies honestly | B |
| C4 | Track C is one dataset | Add a **second RS dataset** (RESISC45 / UC-Merced via HF if reachable); show the finding generalizes within vision — mirrors Track E's cross-model test | B |
| C5 | "Does it know when it's blind?" needs a real baseline, not just a metric | Add **temperature scaling** (post-hoc calibration) and test whether it survives distribution shift (expected: fixes in-distribution ECE, fails under degradation — a genuine finding). This is the vision analog of Track E's abstention prompt | B |
| C6 | Track B: Transformer not at full seed count on secondary mechanisms | Finish the LSTM 5-seed bump (running); bring **Transformer to 5 seeds** on mask/decay/drift; every claim gets a CI | D |
| C7 | Track E: small sample, one quota-limited model | Expand items per condition where quota allows; retry Groq after reset; keep item bootstrap; add one more model if cheap | E |
| C8 | "How many seeds is enough?" is never argued | A short **statistical-power note**: seed-variance and bootstrap-CI width per track; justify the seed counts | C |

---

## 3. Depth moves that are not just caveat-patches

- **B-depth (mechanism, not just curves).** Track B already has the richest result (the
  retention crossover). Add an **optimality-gap vs required-memory-horizon analysis**: quantify
  the information the task requires to be retained vs each architecture's effective memory,
  and explain *why* only the Transformer survives past the blackout horizon. One analysis +
  one figure. This is the "deep anchor" paying off.
- **Unified selective-prediction story.** Risk–coverage is computable in all three tracks
  (RL: abstain = "stay / re-observe" low-confidence; RAG: abstain = "NOT_SUPPORTED"; vision:
  abstain = low max-softmax). A single selective-prediction panel across modalities is a
  strong, novel-feeling synthesis.
- **Reproducibility spine.** One `scripts/reproduce.sh` (or Makefile) that regenerates every
  figure from committed results; a `RESULTS_MANIFEST.md` mapping each figure/table to the
  script + data + seeds that produced it. Depth = a reader can trust and re-run it.
- **A technical report** (`docs/REPORT.md`): abstract, methodology, per-track results,
  cross-modal synthesis, limitations, future work. The artifact that *demonstrates* depth.

---

## 4. Execution queue (ordered; runs after current tasks)

Currently running (Phase 0): `bi0dptdnu` Track B LSTM 5-seed bump (mask done; decay/drift
underway); `bdx8sz9yw` Track C first full run (3 seeds, 4 axes).

> Compute reality: 4-core box. Heavy jobs run **sequentially**, not stacked. Compute-free
> work (code, metrics module, writeups, figures from existing results) is done while jobs run.

**Phase A — solidify in-flight** (on each task's completion)
- A1. Commit `results/track_c/` first-run outputs; sanity-check the degradation + calibration curves.
- A2. When LSTM finishes: regenerate mask/decay/drift figures at 5 seeds; update
  `beacon_SUMMARY.md` + `PROJECT_STATE.md`; narrow the secondary-mechanism caveat.

**Phase B — Track C vision depth** (the thin-CV fix; biggest credibility gain)
- B1. Shared metrics module `scripts/reliability_common.py` (ECE, risk–coverage/AURC,
  bootstrap CIs, selective accuracy) — dedupes Track C and seeds Phase C. *(compute-free)*
- B2. Stronger backbone (small ResNet + light augmentation + more epochs) → credible clean acc;
  confirm calibration finding is backbone-invariant.
- B3. Evaluate on the **EuroSAT-C real corruptions**; report mCE-style aggregate + per-corruption.
- B4. **Temperature scaling** baseline; test survival under degradation.
- B5. **Second RS dataset** (RESISC45/UC-Merced if HF-reachable) degradation+calibration sweep.
- B6. Per-class degradation analysis (which land covers collapse first; is confidence informative per class).

**Phase C — cross-modal synthesis** (the keystone; kills "pile of demos")
- C1. Cross-modal **reliability figure**: normalized degradation-severity x-axis vs normalized
  performance, all three tracks; plus an overconfidence/ECE-under-stress panel.
- C2. **Reliability report card** table (rows = tracks; cols = ceiling, floor, degradation
  slope, calibration under stress, mitigation recovery).
- C3. Unified **selective-prediction** panel across modalities.
- C4. Statistical-power note (C8).

**Phase D — Track B depth**
- D1. Transformer 5-seed on mask/decay/drift (close C6).
- D2. Optimality-gap vs required-memory-horizon analysis + figure.

**Phase E — Track E depth**
- E1. Expand items / retry Groq / optional extra model; refresh cross-model comparison + stats.

**Phase F — presentation & reproducibility**
- F1. `scripts/reproduce.sh` + `RESULTS_MANIFEST.md`.
- F2. `docs/REPORT.md` technical report (the depth-demonstrating narrative).
- F3. Live-site update: vision pillar + cross-modal synthesis section.

---

## 5. Honesty standards (apply to every step)

1. Every headline number carries a seed CI and, for key deltas, an item/episode bootstrap.
2. Absolute scores are reported plainly even when modest; the finding is the *shape* and the
   *calibration*, never a leaderboard claim.
3. Every limitation is stated in-line, not buried: single dataset, synthetic proxy, CPU-small,
   one model, documented seed gaps.
4. Diagnostics are called diagnostics. No step is pitched as state-of-the-art.
5. Nothing is deleted or quarantined to make a result look better; negative results
   (e.g. temperature scaling failing under shift) are kept — they are the interesting part.

---

## 6. Sequencing mechanism

The two running jobs re-wake this session on completion. On each wake: commit that job's
outputs, then advance to the next queue item whose compute is free. Compute-free items
(B1, writeups, figures-from-results) proceed in parallel with running jobs. Progress is
tracked in the session task list mirroring Phases A–F.
