# PROJECT STATE — read this first every session

Context does not persist across sessions. **Start every session by reading this file,
then `docs/RESEARCH_DEFENSE.md` and `docs/MORNING_RUNBOOK.md`.** End every session by
updating this file (what you did, what's next) and committing. Branch:
`claude/festive-fermat-rg0ooj` — do not commit elsewhere.

Last updated: 2026-12-06 (night planning session).

---

## The honest framing (do not overclaim)

The broad question — *does memory help under degraded/partial observation* — is
well-studied (POPGym ICLR'23, POPGym Arcade 2025, Memory Gym JMLR'25). This project is
**not** a novel top-venue contribution as a dungeon benchmark. Its value is in two
distinct deliverables:

- **Track A (portfolio):** a rigorously-executed empirical study — clean ablations,
  pre-registered hypotheses, CIs, honest limitations — demonstrating research capability
  for an Erasmus Mundus **master's** application. This does NOT need novelty; it needs
  rigor and honesty. Ship this first (January deadlines).
- **Track B (contribution):** a sharper, less-covered question in a purpose-built minimal
  probe — *which type of structured degradation (decay/noise/mask/drift) defeats which
  memory mechanism, and how close does each get to the Bayes-optimal filter?* This is the
  path toward a workshop-paper-level contribution. Do this after the application is safe.

The dungeon (Zahramun) is the **motivating application** for Track A. The JRPG richness
(combat, guardians, HP, shrines) is a confound for clean memory science, so Track B does
**not** use it — it uses a minimal probe. Nothing is wasted: the degradation filter, the
"compass" (degraded signal to integrate), and the train/eval/sweep/plot harness all
transfer to Track B.

---

## Where things stand (facts, verified)

- Environment is correct: scripted oracle wins 30/30 (~20 steps); 0/140 seeds unreachable.
- Base task made learnable via: smaller map (22×14), fewer enemies, lower guardian HP,
  shorter episodes (600), potential-based shaping, and the config-gated **quest compass**
  (`env.expose_goal: true`) — the objective's position is always in the obs, degraded by
  the drought.
- No-fog MLP reaches ~85% win-rate; heavy-fog MLP ≈ 0%.
- Compass-error gradient verified monotonic: static 90→15 gives 0.00→2.89 tiles mean
  error, fresh per-step noise (temporally integrable → memory should help).
- **Central claim still UNVERIFIED:** memory (LSTM) > MLP under fog. All positive numbers
  so far are MLP-only. Gate the big sweep on the de-risk check (runbook Step 3).
- A stale-checkpoint contamination bug was found and fixed (same obs size, different
  semantics — always clear `saves/checkpoints` + `results/partial` before the canonical
  run). Contaminated artifacts purged.
- Temporary SessionStart auto-resume hook is DISABLED (`.claude/hooks/session-start.sh`
  returns 0); remove it before the final portfolio push.

Key files: `docs/RESEARCH_DEFENSE.md` (why it's defensible + threats), `docs/MORNING_RUNBOOK.md`
(exact run steps), `scripts/aggregate_table.py` (per-(agent,level) table + H1/H2 reading),
`EXPERIMENTS.md` (original protocol — needs a note that the run config is the eased+compass one).

---

## Session plan (each is one self-contained, committable chunk)

### Track A — portfolio
- **S1 — RUN (next; ~5–6 h, mostly unattended).** Follow `docs/MORNING_RUNBOOK.md`:
  env rebuild if needed → sanity → clear slate → de-risk GATE → full Experiment A sweep
  (3 agents × 5 levels × 3 seeds × 200k, perception_only) → `plots.py` + `aggregate_table.py`
  → draft `RESULTS.md` (H1/H2 verdict + table + figures + honest limits) → commit
  (force-add results.csv + figures). Update this file.
- **S2 — WRITE & POLISH.** 4–6 pp technical report (question, env, method, results,
  limitations incl. "rigorous not novel"); clean README; pin `requirements.txt` via
  `pip freeze`; remove the temporary SessionStart hook. → application-ready.
- **S3 — DECISION POINT.** Ship Track A for the application; then start Track B.

### Track B — contribution (purpose-built minimal probe; no dungeon/combat)
- **S4 — BUILD THE PROBE.** New minimal Gymnasium env (see spec below), reusing the
  existing `DegradationFilter`. Keep it tiny and fast. Sanity-test. No combat, no map-gen.
- **S5 — MECHANISM × MEMORY SWEEP.** Degradation mechanism ∈ {decay, noise, mask, drift,
  all} × intensity levels × agent ∈ {MLP, frame-stack k∈{2,4,8}, LSTM} × seeds. Reuse the
  sweep/eval/plots harness. Produce per-mechanism degradation curves.
- **S6 — BAYES-OPTIMAL REFERENCE (the contribution).** Implement the optimal estimator
  for the known noise model (Kalman filter for linear-Gaussian decay/noise; particle
  filter for masking/drift). Report each architecture's **optimality gap** per mechanism.
  This is the finding: which corruption type each memory class can/can't optimally filter.
- **S7 — STRETCH + WRITE-UP.** Optional Transformer/SSM (e.g. GTrXL or Mamba) baseline;
  short paper / workshop submission.

---

## Minimal probe spec (for S4)

Name suggestion: `zahramun/env/beacon_env.py` → `BeaconTrackingEnv` (keep the Zahramun
theme in flavour text only; mechanics are minimal).

- **World:** small grid (start 11×11; a 1-D line variant is an even cleaner first step).
  Agent at `(ax,ay)` known exactly. A static target ("beacon") at `(tx,ty)`.
- **Observation (low-dim, ~6–10 floats):** exact agent position; **degraded** beacon
  estimate (pass true beacon pos through `DegradationFilter` with a selected mechanism +
  intensity, fresh each step); memory-stability scalar; optionally last action.
- **Action:** 4-neighbour move (+ optional no-op).
- **Reward:** potential-based shaping toward the TRUE beacon; +1 and terminate on reaching
  it; small step penalty; truncate at e.g. 100 steps.
- **Degradation mechanisms (isolatable via config, reuse DegradationFilter):**
  decay (staleness), noise (Gaussian), masking (dropout to UNKNOWN), drift (biased walk).
- **Why it's clean:** success depends ONLY on integrating the degraded beacon signal over
  time; no combat/survival confound; optimal estimator is analytic → optimality gap.
- **Agents:** MLP (no memory), PPO+frame-stack k∈{2,4,8} (bounded window), RecurrentPPO/LSTM
  (unbounded). All already wired in `training/train.py`.
- **Metrics:** success rate, steps-to-target, and (vs optimal filter) the gap in
  localization error / success.

---

## Open decisions / notes
- Track A scope is FIXED: 3 agents × 5 levels × 3 seeds × 200k, perception_only. Do not
  expand it; extra novelty goes to Track B.
- Keep `expose_goal` off by default in config history so the original benchmark is
  preserved; the eased+compass values are what the reported runs use (state this in RESULTS).
- If the S1 de-risk gate fails (LSTM ≈ MLP at high fog), STOP and record it here before
  burning the full sweep; it may itself be a finding, or signal a degradation-design fix.
