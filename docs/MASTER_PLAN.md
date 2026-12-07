# MASTER PLAN — multi-track research program

A coherent research program with one spine:
**how agents and perception systems cope when their sense of the world degrades in
structured ways — measured against the optimal estimator.**
Instantiated in three domains, each a standalone project:

- **Zahramun** — abstract POMDP (reinforcement learning).  *(this repo)*
- **CV project** — the same degradation idea on vision.      *(new repo)*
- **Robotics project** — navigation under degraded localization. *(new repo)*

Shared methodological kernel (reused everywhere): a **degradation knob** with four
isolatable mechanisms (decay / noise / masking / drift) × intensity; a **memory axis**
(no-memory → bounded window → unbounded recurrence → optional transformer/SSM); and an
**optimal-estimator reference** (Kalman/particle filter) to measure each model's
*optimality gap* per mechanism. This spine is the throughline of the whole portfolio.

How to use this file: each session below has a **paste-ready prompt**. Open a fresh
session, paste the prompt, and only that chunk runs. Every session follows the Entry/Exit
rituals in `docs/EXECUTION_PLAN.md` (read state first, commit + update state last).

Honest framing (keep it): none of these is a field-first breakthrough; their strength is
sharp questions, clean controlled execution, and the optimality-gap framing grounded in
estimation/signals theory. Overclaiming novelty is a liability — don't.

Legend: **[CPU-ok]** runs here; **[needs more]** wants your own machine / GPU / a sim and
should be confirmed feasible in its first session.

---

## 2026-12-07 UPDATE — Pivot: the minimal probe is now the primary deliverable

The dungeon Experiment A (Track A, Sessions A1–A3) is **retired as the headline.**
Its de-risk gate failed: the memoryless MLP won only **0.06 / 0.00** at the
*easiest* level (`static90`) after 200k steps and the documented "~85% at 200k"
does not reproduce from a clean slate; RecurrentPPO is ~5 h/cell here, so the full
sweep is multi-day. Numbers in `PROJECT_STATE.md` (2026-12-07).

The portfolio deliverable is now the **BeaconTrackingEnv** probe plus its
**optimality-gap** study — i.e. the program's own spine (degradation knob + memory
axis + optimal-estimator reference) made the main event instead of a later upgrade.
It is more feasible (trains in minutes on CPU) and more defensible (an analytic
Bayes-optimal baseline the dungeon could never provide). The dungeon stays in the
repo only as a one-paragraph motivating illustration.

**Revised order:** B4 (done) → B6 (optimal filter — the contribution) → B5
(mechanism × intensity sweep; scoped to CPU here, full grid on cloud) → write-up →
B7. Tracks C/D unchanged and still reuse the spine.

---

# TRACK A — Zahramun dungeon (RETIRED as headline; kept as motivating illustration)

Sessions A1–A3 are superseded by the 2026-12-07 pivot. A1 (dungeon Experiment A)
is **not** being run — the gate failed; do not burn the sweep. Original steps
remain in `docs/EXECUTION_PLAN.md` / `docs/MORNING_RUNBOOK.md` for reference only.

### Session A1 — Run Experiment A  [CPU-ok, ~5–6 h]
PROMPT:
> Read `PROJECT_STATE.md`, `docs/MORNING_RUNBOOK.md`, `docs/EXECUTION_PLAN.md`. Do Session 1
> (Track A): run the de-risk gate first and show me the LSTM-vs-MLP win-rates before
> committing the full sweep; if the gate passes, run the full Experiment A sweep, then
> generate Figure 1, Figure 3, and the aggregate table, draft `RESULTS.md` with the H1/H2
> verdict and honest limitations, commit everything (force-add results.csv + figures), and
> update `PROJECT_STATE.md`. Keep a Monitor on the log so the box doesn't idle-suspend.

### Session A2 — Write-up & repo polish  [CPU-ok, ~2–3 h]
PROMPT:
> Read `PROJECT_STATE.md` and `docs/RESEARCH_DEFENSE.md`. Do Session 2 (Track A): write
> `docs/REPORT.md` (4–6 pp: problem, related work with POPGym/Memory Gym cited honestly,
> environment + Memory Drought, method incl. ablations/static levels/compass/metrics/
> baselines, results with the figures and table, limitations, future work = Track B).
> Rewrite `README.md` for a newcomer with the figures and a one-command reproduce. Pin deps
> (`pip freeze > requirements.lock.txt`). Remove the temporary SessionStart hook and its
> entry in `.claude/settings.json`. Note in `EXPERIMENTS.md` that reported runs use the
> eased+compass config. Commit and update `PROJECT_STATE.md`.

### Session A3 — Merge to main + decision checkpoint  [CPU-ok, ~30 min]
PROMPT:
> Read `PROJECT_STATE.md`. Do Session 3 (Track A): confirm Track A is shippable, open a PR
> from `claude/festive-fermat-rg0ooj` to `main` (ask me before merging), tag the state as the
> CV-ready portfolio version, and record the go/no-go for starting Track B in `PROJECT_STATE.md`.

---

# TRACK B — Zahramun contribution (the sharp upgrade)

### Session B4 — Build the minimal probe  [DONE 2026-12-07]
**DONE** (commit `93b88a5`): `zahramun/env/beacon_env.py` (`BeaconTrackingEnv`),
`zahramun/tests/test_beacon_sanity.py` (5/5), and `train.py`+`evaluate.py` accept
`--env beacon --mechanism <m>` with `--static` reused as the intensity knob. Smoke
(80k steps): under noise@3.0 LSTM 0.86 win / 34.6 steps beats MLP 0.76 / 49.7 — the
predicted memory benefit; mask@0.5 does not separate (too easy).
**Deviation (deliberate):** the probe uses its own *clean generative* degradation
(a precise per-mechanism model), NOT the dungeon `DegradationFilter`, so the
Bayes-optimal filter in B6 is exact. This matches the program spine (the
degradation knob) better than the original B4 wording.
ORIGINAL PROMPT (for history):
> Read `PROJECT_STATE.md` (probe spec) and `docs/EXECUTION_PLAN.md` (Session 4). Build
> `zahramun/env/beacon_env.py` → `BeaconTrackingEnv`: small grid, exact agent position, a
> degraded beacon estimate via the existing `DegradationFilter` with a mechanism selector
> {decay,noise,mask,drift,all} + intensity, potential-based shaping to the true beacon,
> reach-to-win, ~100-step truncation. Add `zahramun/tests/test_beacon_sanity.py` (obs shape,
> an episode runs, a scripted oracle solves it, degradation visibly changes the signal).
> Make `training/train.py` accept the new env. Smoke-train one MLP run. Commit + update state.

### Session B5 — Mechanism × memory sweep  [scoped-CPU here / full grid = cloud]
NOTE (2026-12-07): RecurrentPPO is ~30 min/cell even on the probe, so the full grid
{5 mechanisms × ~5 intensities × 4 agents × 3 seeds} is a multi-day run here. Do it
scoped on CPU (start with noise, few seeds); push the full grid to the cloud box.
`run_sweep.py` gains `--env/--mechanism` axes in this session.
PROMPT:
> Read `PROJECT_STATE.md`. Do Session 5 (Track B): extend `scripts/run_sweep.py` to sweep
> mechanism {decay,noise,mask,drift,all} × intensity × agent {MLP, frame-stack k=2,4,8, LSTM}
> × seeds on `BeaconTrackingEnv`. De-risk one high-intensity cell per agent first. Produce one
> degradation curve per mechanism (performance vs intensity, line per agent). Commit results +
> figures + a short findings note. Update state.

### Session B6 — Bayes-optimal reference + optimality gap  [CPU-ok, ~3–5 h] ← the contribution
PROMPT:
> Read `PROJECT_STATE.md` and `docs/RESEARCH_DEFENSE.md`. Do Session 6 (Track B): implement the
> optimal estimator for the known noise model — a Kalman filter for linear-Gaussian cases
> (decay, Gaussian noise) and a particle filter for masking/drift. Define an optimal-filter
> agent as the performance ceiling. For each mechanism, report every architecture's
> **optimality gap** (performance and/or implied localization error vs optimal). Make the
> figures/table and write the findings: which corruption type each memory class can and cannot
> optimally integrate. Commit + update state.

### Session B7 — Stretch + write-up  [needs more for transformer; CPU-ok otherwise]
PROMPT:
> Read `PROJECT_STATE.md`. Do Session 7 (Track B): (optional) add one modern memory baseline
> (GTrXL transformer or Mamba/SSM policy) — confirm feasibility/runtime first and keep it
> optional. Then draft a short workshop-format paper combining Track A + B (the program,
> the degradation knob, the optimality-gap results). Commit the draft; propose a venue.

---

# TRACK C — Computer Vision project (new repo)  [some sessions needs-more]

Project: **"Temporal visual memory under structured frame degradation."** A moving-object
video task (moving-MNIST-style synthetic video) where frames degrade via the SAME four
mechanisms (blur≈decay, noise, occlusion≈masking, motion-drift). Study how visual-memory
models cope vs a classical tracker. Reuses the program's spine on pixels.

Repo: create `LochanPS/visual-memory-degradation` (or similar) and add it to the session.

### Session C1 — Scaffold + feasibility  [CPU-ok]
PROMPT:
> New CV project. First create/attach the repo `LochanPS/<cv-repo>`; if it isn't attached,
> tell me to create it and add it, then continue. Read this file's Track C section. Scaffold
> the repo: a `PROJECT_STATE.md` (copy the spine + honest-framing text from the Zahramun one),
> a synthetic **moving-object video generator** (a small digit/blob moving on a grid, N frames),
> and a **frame `DegradationFilter`** mirroring Zahramun's four mechanisms on images (Gaussian
> blur, additive noise, random-patch occlusion, positional drift of the rendered object).
> Write a sanity test (shapes, a clip renders, each mechanism visibly changes frames). Keep
> images small (e.g. 32×32, 16–20 frames) so it is CPU-trainable. Commit + write PROJECT_STATE.

### Session C2 — Baselines + task  [needs-more: confirm CPU runtime; else your machine/Colab]
PROMPT:
> Read the CV repo `PROJECT_STATE.md`. Define the task (e.g. per-frame or end-of-clip object
> localization/classification from the degraded clip) and implement the memory axis:
> single-frame CNN (no memory), CNN+frame-stack, ConvLSTM, and (optional) a small video
> transformer. Add a train loop + eval. Smoke-train the CNN on clean clips to confirm the task
> is learnable and CPU-feasible; if too slow, note GPU/Colab is needed and stop. Commit + state.

### Session C3 — Degradation sweep + optimal tracker  [needs-more]
PROMPT:
> Read the CV repo `PROJECT_STATE.md`. Sweep mechanism × intensity × model × seeds. Add the
> classical ceiling: a **Kalman tracker on the true object trajectory** (optimal under
> linear-Gaussian motion+noise) as the optimality reference; measure each model's optimality
> gap per mechanism. Produce per-mechanism curves + the gap table. Commit + findings note + state.

### Session C4 — Write-up  [CPU-ok]
PROMPT:
> Read the CV repo `PROJECT_STATE.md`. Write `docs/REPORT.md` (same structure as Zahramun),
> README with figures, pinned deps, honest limitations and the shared-spine framing. Commit + state.

---

# TRACK D — Robotics project (new repo)  [some sessions needs-more]

Project: **"Point-robot navigation under degraded localization: learned memory vs EKF."**
A lightweight 2D continuous point-robot (custom Gymnasium env, no heavy deps) must reach a
goal while its localization estimate degrades via the four mechanisms. Compare learned
memory policies to the robotics-standard **EKF/particle-filter + controller** — the natural
optimal reference, and a perfect IFRoS fit.

Repo: create `LochanPS/nav-under-degraded-localization` (or similar) and add it to the session.

### Session D1 — Scaffold + 2D robot env  [CPU-ok]
PROMPT:
> New robotics project. First create/attach the repo `LochanPS/<robo-repo>`; if not attached,
> tell me to create and add it, then continue. Read this file's Track D section. Scaffold the
> repo with a `PROJECT_STATE.md` (copy spine + honest framing) and a custom 2D continuous
> point-robot Gymnasium env: state = true (x,y,heading); action = velocity/turn; observation =
> a **degraded localization estimate** via a `DegradationFilter` (decay/noise/mask/drift) +
> goal-relative info; reward = progress to goal, reach-to-win, truncation. Sanity test + a
> scripted oracle (acts on true state) that solves it. Commit + PROJECT_STATE. [CPU-ok]

### Session D2 — Learned policies + classical EKF baseline  [needs-more: confirm runtime]
PROMPT:
> Read the robotics repo `PROJECT_STATE.md`. Implement the memory axis (MLP, frame-stack,
> LSTM policies) and the **classical reference**: an EKF (or particle filter) estimating robot
> pose from the degraded observations, feeding a simple go-to-goal controller. Smoke-train and
> confirm the learned MLP solves the clean case; note if GPU/your-machine needed. Commit + state.

### Session D3 — Degradation sweep + optimality gap  [needs-more]
PROMPT:
> Read the robotics repo `PROJECT_STATE.md`. Sweep mechanism × intensity × policy × seeds.
> Compare learned policies to the EKF+controller ceiling; report the optimality gap per
> mechanism (success rate, path efficiency, localization error). Per-mechanism curves + table.
> Commit + findings note + state.

### Session D4 — Write-up + (optional) PyBullet realism  [needs-more for PyBullet]
PROMPT:
> Read the robotics repo `PROJECT_STATE.md`. Write `docs/REPORT.md`, README with figures,
> pinned deps, limitations, shared-spine framing. Optional stretch: port one scenario to a
> PyBullet differential-drive robot for realism (confirm feasibility first; likely your
> machine/GPU). Commit + state.

---

# CROSS-CUTTING

### Session X1 — Research-program one-pager  [CPU-ok, ~1 h] (after A2, before heavy Track C/D)
PROMPT:
> Read `PROJECT_STATE.md` across the projects you can see. Write a one-page `RESEARCH_PROGRAM.md`
> (in whichever repo I say, or give it to me as text) stating the throughline — structured
> perceptual degradation + the optimality gap, from a signals/estimation foundation — and how
> Zahramun, the CV project, and the robotics project each instantiate it. This is the backbone
> of my statements of purpose. Keep scholarship/application strategy OUT of any public repo.

---

# SEQUENCING, DEPENDENCIES, GUARDRAILS

**Order (revised 2026-12-07 after the pivot):** B4 (done) → B6 (optimal filter — the
contribution; CPU) → B5 (mechanism × intensity sweep; scoped CPU here, full grid on
cloud) → write-up → B7, then Track C, then Track D. The retired dungeon sessions
A1–A3 are skipped. B6 is the single highest-value session. C and D reuse the spine,
so do them after B6 so the optimal-filter pattern is settled.

**Dependencies:** C and D each need a NEW GitHub repo you create and attach (this session can
only reach the Zahramun repo). CV/robotics training may exceed this CPU box — each track's
first/second session checks feasibility and says if your machine/GPU/Colab is needed before
scaling up.

**Guardrails (every session):** set `OMP_NUM_THREADS=1 …`; clear `saves/checkpoints` +
`results/partial` before any canonical run; gate every expensive sweep on a cheap de-risk;
commit + push + update that repo's `PROJECT_STATE.md` before ending; keep scholarship strategy
out of public repos; don't overclaim novelty.

**Later / lower priority (your call, if time remains):** quantum-lab simulation software
(QuanTEEM/QUARMEN), post-quantum crypto / seqr (CYBERUS/CyberMACS), and a hardware/RF/DSP
project (EMIMEP/MICROSCOM/CoDaS) — plan these as their own master plans when you reach them.
