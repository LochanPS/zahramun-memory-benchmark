# EXECUTION PLAN — one session per step

How to use: each numbered session is self-contained. **Open a session, say "do Session N",
and only that chunk runs.** Every session begins with the Entry Ritual and ends with the
Exit Ritual so the next (fresh-context) session picks up cleanly.

**Entry Ritual (start of every session):**
1. Read `PROJECT_STATE.md`, then `docs/RESEARCH_DEFENSE.md`, then this file.
2. `git pull` / confirm on branch `claude/festive-fermat-rg0ooj`.
3. If `.venv` is missing (fresh container), do Runbook Step 0.

**Exit Ritual (end of every session):**
1. Commit all work with a clear message (+ push).
2. Update `PROJECT_STATE.md` "Where things stand" and mark the session done.
3. State in one line what the next session should do.

---

# TRACK A — Portfolio deliverable (do first; scholarship deadlines)

## Session 1 — RUN Experiment A  (~5–6 h, mostly unattended)
**Goal:** produce the real H1/H2 result + figures + table + draft RESULTS.md.
**Steps** (full detail in `docs/MORNING_RUNBOOK.md`):
1. Entry ritual; `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`.
2. Sanity: `python -m zahramun.tests.test_env_sanity` → expect 5/5.
3. Clean slate: `rm -rf results/partial saves/checkpoints`.
4. **De-risk GATE** (~75 min): train ppo + recurrent_ppo at levels 90 & 15, seed 0.
   Read the 4 win-rates. GO only if `ppo@90≈0.7–0.9` AND `recurrent_ppo@15 > ppo@15`.
   If the gate fails, STOP, record the numbers in PROJECT_STATE, and triage per
   RESEARCH_DEFENSE §5 (don't burn the 5 h).
5. **Full sweep** (~4.5 h): all 3 agents × levels 90 70 50 30 15 × seeds 0 1 2,
   `--timesteps 200000 --ablation perception_only --jobs 4 --resume`. Keep a Monitor on
   the log so the container doesn't idle-suspend.
6. `python scripts/plots.py` → `results/figures/fig1_win_rate.png`, `fig3_revisit.png`.
7. `python scripts/aggregate_table.py` → `results/table.md` + H1/H2 reading.
8. Draft `RESULTS.md`: headline verdict (does memory recover win-rate as fog rises? where's
   the collapse band?), the table, the two figures, honest limitations.
**Exit deliverable:** committed `results/results.csv` (force-add), figures, `RESULTS.md`.

## Session 2 — WRITE-UP & REPO POLISH  (~2–3 h, no heavy compute)
**Goal:** make it application-ready and self-explanatory to a stranger.
**Steps:**
1. Technical report `docs/REPORT.md` (4–6 pp): Problem & motivation → Related work (POPGym,
   Memory Gym — cite, and state honestly how this differs/overlaps) → Environment & the
   Memory Drought → Method (ablations, static levels, the compass, metrics, baselines) →
   Results (H1/H2, figures, table) → Limitations (RESEARCH_DEFENSE §7) → Future work (Track B).
2. Rewrite `README.md` top section for a newcomer; add the figures; one-command reproduce.
3. `pip freeze > requirements.lock.txt` (keep `requirements.txt` as ranges); note versions.
4. Remove the temporary SessionStart hook: delete `.claude/hooks/session-start.sh` and its
   entry in `.claude/settings.json`.
5. Update `EXPERIMENTS.md` with a short note: reported runs use the eased+compass config.
**Exit deliverable:** committed report, polished README, pinned deps, hook removed.
→ **At this point Track A is DONE and usable on your CV / applications.**

## Session 3 — DECISION CHECKPOINT  (~30 min)
Confirm Track A is shippable. Then green-light Track B. Record the decision in PROJECT_STATE.

---

# TRACK B — Research contribution (after the application is safe)

## Session 4 — BUILD THE MINIMAL PROBE  (~2–3 h, light compute)
**Goal:** a clean, fast, confound-free memory environment (no dungeon/combat).
**Steps:**
1. Create `zahramun/env/beacon_env.py` → `BeaconTrackingEnv` per the spec in PROJECT_STATE.
   Small grid; exact agent pos; **degraded beacon estimate via the existing
   `DegradationFilter`**; mechanism selector {decay, noise, mask, drift, all} + intensity;
   potential-based shaping to true beacon; reach-to-win; ~100-step truncation.
2. Register it; write `zahramun/tests/test_beacon_sanity.py` (obs shape, episode runs,
   a scripted oracle solves it easily, degradation visibly changes the beacon signal).
3. Make `training/train.py` / `scripts/*` accept the new env (an `--env` flag or a sibling
   config). Reuse the sweep/eval/plot harness unchanged where possible.
**Exit deliverable:** committed env + passing sanity test + one smoke-trained MLP run.

## Session 5 — MECHANISM × MEMORY SWEEP  (~4–8 h compute, gate-first)
**Goal:** per-mechanism degradation curves across memory classes.
**Steps:**
1. De-risk first: one high-intensity cell per agent class; confirm the gradient separates.
2. Sweep: mechanism {decay, noise, mask, drift, all} × intensity levels × agent
   {MLP, frame-stack k=2,4,8, LSTM} × seeds. Reuse `run_sweep.py` (extend its axes).
3. Plots: one degradation curve per mechanism (win/return vs intensity, line per agent).
**Exit deliverable:** committed results + per-mechanism figures + a short findings note.

## Session 6 — BAYES-OPTIMAL REFERENCE  (the actual contribution; ~3–5 h)
**Goal:** measure how close each memory architecture gets to optimal filtering.
**Steps:**
1. Implement the optimal estimator for the known noise model: Kalman filter for the
   linear-Gaussian cases (decay, Gaussian noise); a particle filter for masking/drift.
2. Define an "optimal-filter agent" (acts on the filtered belief) as the performance ceiling.
3. Report each architecture's **optimality gap** per mechanism (performance and/or implied
   localization error vs the optimal filter). This is the finding: *which corruption type
   each memory class can and cannot optimally integrate.*
**Exit deliverable:** committed filter code + optimality-gap figures/table + findings note.

## Session 7 — STRETCH + WRITE-UP  (open-ended)
1. Optional modern baseline: a Transformer (e.g. GTrXL) or SSM (Mamba) policy — the only
   genuinely slow/involved part; keep it optional.
2. Short paper (workshop format): this is the publishable-leaning artifact.
**Exit deliverable:** committed paper draft; decide on a workshop/venue.

---

## Guardrails that apply to every session
- Thread env vars set before any training (`OMP_NUM_THREADS=1 …`).
- Always clear `saves/checkpoints` + `results/partial` before a canonical run (stale-
  checkpoint contamination has the same obs size and is NOT auto-detected).
- Gate every expensive sweep on a cheap de-risk check first.
- Commit + push + update PROJECT_STATE before ending a session.
- Don't expand Track A's scope; new ideas go to Track B.
