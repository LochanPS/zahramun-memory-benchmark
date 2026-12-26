# Contribution & definition of done

The one place that answers: *what did this project set out to show, what did we actually
prove/show, where does it honestly stop, and what is left to make the contribution
legible?* If you read nothing else, read this.

---

## The question we set out to answer

> **When task-relevant information is removed from a system's input, does its expressed
> confidence fall with its competence — and if not, can the coupling be restored?**

Asked across three deliberately different systems (RL memory, vision, retrieval-augmented
LLMs) so the answer can't be a quirk of one task.

---

## What we actually established (claims, with honest status)

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | **Confident blindness is real and recurs cross-modally** — under information loss, competence falls while expressed confidence lags. | **Shown** (3 modalities, incl. a *pretrained* ResNet-50 and a *non-EO* dataset) | Tracks B/C/E; `results/track_c_gpu/` |
| 2 | **A single global temperature cannot fix it** — residual calibration error is lower-bounded by the variance of the per-input optimal temperature (heteroscedastic ⇒ no scalar suffices). | **Proved** (+ exact toy confirms, r=0.99) | `docs/THEORY.md`, `results/theory/` |
| 3 | **Internal-agreement fixes share the blind spot and fail in the severe regime** — ensemble disagreement collapses under correlated errors; RAG self-consistency collapses on consistent fabrication. | **Shown** (vision + RAG) | `results/track_c_ensemble/`, `results/track_e_selfconsistency/` |
| 4 | **External grounding is the affirmative fix — bounded by collusion** — an independent verifier abstains on 68.5% of RAG fabrications (1.00→0.315) where self-consistency caught 0%, but is fooled when a misleading passage *states* the wrong answer. | **Shown** | `results/track_e_verifier/` |
| 5 | **Unifying principle** — a reliability signal helps only if it is *independent of* and *outside* the failure's blind spot; temperature is inside it, internal agreement shares it, external grounding escapes it until itself corrupted. | **Framework** (synthesizes 1–4 + theory) | `docs/REPORT.md` §6–§7 |

**That is a complete, self-consistent arc: problem → impossibility proof → why the obvious
fixes fail → a fix that works, with its limit → one principle that explains all of it.**

---

## What we explicitly do NOT claim (the honest boundary)

- Not a universal "law" — the cross-modal axis is shape-only normalization, not a measured
  invariant; no single cross-modal scalar.
- Single instantiations per modality (diagnostics, not benchmarks).
- The RL leg is a **qualitative parallel**, not a memory-architecture result (it tensions
  with POPGym's RNNs-beat-transformers finding; flagged).
- Small-n in places (RAG fabricator at n=20 for command-a; n=200 for the open models).
- Degradations are partly synthetic; "severe" is dataset-dependent.
- We do not claim external grounding is *the* general fix — only that it works where
  internal signals can't, and fails under collusion.

---

## Completion dashboard

**Research & evidence — ~97% done.**
- [x] Track B (RL) + Bayes ceilings recomputed from raw
- [x] Track C (vision): CPU + GPU pretrained ResNet-50 + non-EO CIFAR-10
- [x] Track E (RAG): multi-model abstention, n=200 open-model, provider probe
- [x] Theory: DPI/Fano + single-temperature impossibility proof + exact toy
- [x] Fixes: cheap (fails) → ensemble (partial) → self-consistency (fails) → verifier (works, bounded)
- [x] RL confidence leg (policy entropy) in Panel B
- [x] Cross-modal synthesis figure + report card
- [x] Reproducibility spine (`reproduce.sh`, `RESULTS_MANIFEST.md`)
- [x] Honest limitations (`LIMITATIONS.md`) + literature positioning (`REPORT.md` §8, `STRATEGIC_REVIEW.md`)
- [x] AUGRC alongside AURC — wired into `scripts/reliability_common.py` (self-test passes)
- [ ] *(optional)* real CIFAR-10-C; a second RL architecture — diminishing returns

**Packaging / "showcase the value" — ~75% done.**
- [x] Technical report (`docs/REPORT.md`) + live-site source (`docs/index.html`)
- [x] This contribution statement
- [x] **Consolidated 1-page abstract** — `docs/ABSTRACT.md`
- [ ] **Site made live** (Pages → branch `/docs`, or a preview) so it's shareable — the last required step
- [ ] *(optional, if aiming beyond portfolio)* a short arXiv/workshop write-up

---

## Definition of done (the stopping line)

**The project is "done — contribution established" when:**
1. Claims 1–5 are stated, evidenced, and honestly bounded — **done.**
2. There is a single-read **abstract/overview** a stranger can grasp in two minutes —
   **done** (`docs/ABSTRACT.md`).
3. The work is **shareable** (a live link) — **the one remaining required step.**

So only **#3 remains**: make the site live (repo Settings → Pages → branch
`claude/festive-fermat-rg0ooj` → `/docs`), or take an instant preview. Everything past that
— real CIFAR-10-C, a second RL architecture, an arXiv paper — is *optional strengthening*,
not required for the contribution to stand. Given the cost-sensitivity and the diminishing
returns already reached, **the recommended stopping point is: publish the link, and stop.**

**One-sentence statement of what we proved:**
> *Across RL, vision, and retrieval-augmented LLMs, systems stay confident as information
> is removed from their inputs; a single global temperature provably cannot repair the
> resulting miscalibration; the obvious internal fixes fail because they share the model's
> blind spot; and the coupling is restored only by a signal that is independent of and
> external to that blind spot — which itself fails when the external evidence is corrupted.*
