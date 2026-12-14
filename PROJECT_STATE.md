# PROJECT STATE — read this first every session

Context does not persist across sessions. **Start every session by reading this file,
then `docs/RESEARCH_DEFENSE.md` and `docs/MORNING_RUNBOOK.md`.** End every session by
updating this file (what you did, what's next) and committing. Branch:
`claude/festive-fermat-rg0ooj` — do not commit elsewhere.

Last updated: 2026-12-14 (seed bump + POPGym + Track E real-LLM runs — see next section).

---

## 2026-12-14 — Track B consolidated; Track E (RAG) real-LLM frontier

**Track B (beacon probe) is substantively complete and is the headline study.**
On `claude/festive-fermat-rg0ooj`, pushed:
- Full mechanism × intensity × agent grid vs Bayes-optimal (the 2026-12-08 run).
- **Seed bump:** MLP and frame-stack are now at **10 seeds** on the two headline
  mechanisms (noise, blackout) — `results/results_{noise,blackout}.csv`,
  `train_seed` column. `beacon_SUMMARY.md` updated to the 10-seed numbers with
  per-seed error bars on the win-rate figures.
- **External validity:** POPGym replication reproduces the two-axis story on a
  public benchmark — `results/popgym_findings.md` (+ `results/popgym/results.csv`).
  RepeatPrevious recall tracks window length; position-only CartPole = filtering.

**Track B statistical status (updated 2026-12-14):** LSTM and Transformer are
now at **5 seeds on blackout** (the retention axis that carries the crossover
claim); MLP/frame-stack at 10 on noise+blackout. The retention crossover is
reported with per-seed 95% t-CIs in `beacon_SUMMARY.md`: Transformer's point
estimate exceeds LSTM at every H≥8, consistent across all 5 seeds, though
single-level CIs overlap (directionally robust, not a clean per-horizon
separation). **Both headline axes — noise (filtering) and blackout (retention) —
are now at 5 seeds for LSTM and Transformer** (MLP/frame-stack at 10), with
per-seed 95% t-CIs in `beacon_SUMMARY.md`. The only arms still at 3 seeds are
mask/decay/drift, which are secondary mechanisms not part of the headline
claims. Everything that makes the study a story is present and seed-backed.

**Track E (RAG under degraded retrieval) — working v1, active frontier.**
`track_e/` package + `scripts/track_e_real.py` (any OpenAI-compatible endpoint,
proxy-injected Bearer, on-disk cache, graceful per-day-quota stop). Three real
models run on a SQuAD subset (`track_e/data/squad_subset.jsonl`):
- Gemini 3.5 Flash-Lite (12 items), Cohere command-a (20 items), Groq
  gpt-oss-20b (partial, quota-cut at 16/21).
- Cross-model table: `results/track_e_model_comparison.md`.
- **Findings (consistent across models):** staleness collapses *universally*
  (~0.05–0.10, even on the weakest model); missing-gold calibration *diverges*
  (Gemini abstains 100%, Cohere fabricates 100%); noise/distractor/contradiction/
  position are tolerated.
- **Caveat:** n≤20, **1 seed** → the ± are placeholders, not CIs.

**Next on Track E (highest value, quota-permitting):** free-tier API quota is the
bottleneck (Gemini ~20/day, Groq quota-cut, several paid keys dead). Do NOT add
more models or more knobs — spend the scarce quota on **depth**: a focused
multi-seed run on the two knobs that matter (`--knobs staleness,missing_gold`,
added to `track_e_real.py`) on Cohere (most generous free tier), to turn the
placeholder ± into real CIs. Cloudflare/Kilo keys declined as scope creep.

**Tracks C (vision) / D (robotics):** scaffolded in MASTER_PLAN only, NOT started.
Not required for the application.

---

## 2026-12-08 — Full study complete: filtering vs retention, 4-agent, vs optimal

The cloud run is done. Headline in `results/beacon_SUMMARY.md` (read it first).

**What ran (all committed + pushed on `claude/festive-fermat-rg0ooj`):** the full
mechanism × memory × intensity grid, 3 seeds, 50 eval episodes/cell, fair
budgets (MLP/frame-stack @150k, LSTM/Transformer @400k), each vs its Bayes-optimal
ceiling. Five mechanisms: noise, mask, decay, drift (filtering) + **blackout**
(new retention-horizon axis). Four agents: MLP, frame-stack k=4, LSTM, and a new
**Transformer** (`transformer_ppo`, attention over a 16-step window;
`zahramun/models/transformer_extractor.py`). Transformer run on noise + blackout
this round.

**Result (lead with the optimality gap; honest):**
- **Filtering:** frame-stack (bounded window) is the best learned agent at nearly
  every corrupted level of every mechanism. LSTM never leads; Transformer also
  fails to beat frame-stack → "extra memory doesn't help when the signal is
  always available" is NOT an LSTM artifact (two long-memory archs confirm it).
  Big gaps to optimal remain (learned 0.2–0.6 vs ceiling ~1.0). drift is the only
  mechanism whose ceiling itself falls (→0.47).
- **Retention (blackout):** the crossover. ≤ k=4 (H2/H4) frame-stack wins; beyond
  it (H8/H16) the Transformer's 16-window is the ONLY agent that retains, ~2×
  others (H8 0.50 vs 0.30/0.19/0.17; H16 0.41 vs ~0.20). LSTM never beats the
  memoryless MLP at long H — capacity it cannot be trained (under PPO) to use.
- **Net:** memory matters exactly when the retention horizon exceeds the bounded
  window, AND only for an architecture trainable to use it (attention yes, PPO+
  LSTM no). Fair 400k budget did not rescue recurrence.

**Caveats (stated, not hidden):** both headline axes (noise + blackout) now at
5 seeds for LSTM/Transformer with CIs (crossover directionally robust, single-
level CIs overlap); mask/decay/drift still 3 seeds (secondary); Transformer is
bounded 16-window attention, not full-episode; Transformer clean
win 0.94 (slightly harder to train to ceiling); single env family.

**Next (Track B → workshop):** (1) bump headline mechanisms to 5–10 seeds + CIs;
(2) extend Transformer to mask/decay/drift; (3) external validity on an existing
POMDP benchmark (POPGym); (4) optional Mamba/SSM arm to complete the memory axis;
(5) adoption packaging (pip + Gymnasium API + one-command benchmark +
register_agent hook) toward "a memory probe others test on"; (6) workshop draft.
Then Tracks C (vision) and D (robotics) per `docs/MASTER_PLAN.md`.

---

## 2026-12-07 — PIVOT to the minimal probe (decision + evidence)

**The dungeon is retired as the experimental vehicle.** Running the Experiment A
de-risk gate on a clean slate exposed that the dungeon is not viable here:

- **Gate failed at the baseline.** Memoryless MLP at the *easiest* level
  (`static90`, exact compass) won only **0.06** (stochastic) / **0.00**
  (deterministic) after 200k steps; `static15` won 0.10. The learning curve
  climbs steadily (0→10% over 200k, return −71→−41), so it is *undertraining*,
  not a bug — config verified (`expose_goal: true` active), clean slate
  confirmed. **The documented "~85% MLP at 200k" does NOT reproduce.** 200k is
  far too few for this task.
- **Compute is infeasible here.** On this Windows laptop RecurrentPPO is
  ~5 h/cell even at 200k; the full 45-cell sweep is multi-day, and the budget
  needed to fix the baseline makes it worse. The runbook assumed a cloud box.

**Decision (user-approved): promote the former Track B minimal probe to the
headline project.** It removes both problems at once — the dungeon's JRPG
confound (combat/survival) *and* the compute wall — and it adds the thing the
dungeon can never give: an **analytic Bayes-optimal reference** → an
**optimality gap** per architecture. That reads as real research for the
application far better than a hand-patched dungeon.

**Built today:** `zahramun/env/beacon_env.py` (`BeaconTrackingEnv` — low-dim
static-target localisation POMDP; four isolatable degradation mechanisms
`clean/noise/mask/decay/drift`, each with a well-defined generative model so the
optimal filter is exact). Sanity `zahramun/tests/test_beacon_sanity.py` → 5/5
(scripted oracle 30/30 clean and under heavy noise; every mechanism visibly
corrupts the signal). `training/train.py` + `scripts/evaluate.py` take
`--env beacon --mechanism <m>` with `--static` reused as the intensity knob
(so `run_sweep.py --levels` maps onto intensity).

**Smoke evidence (80k steps/cell, ~minutes — not hours):**

| mechanism | MLP (no memory) | LSTM (memory) | reading |
|---|---|---|---|
| mask@0.5 | 0.88 win, 39.0 steps | 0.80 win, 39.8 steps | too easy; no separation |
| noise@3.0 | 0.76 win, 49.7 steps | **0.86 win, 34.6 steps** | **memory wins + 30% fewer steps** |

Under integrable i.i.d. noise the recurrent agent filters the signal — a clean,
predicted H1 benefit. mask@0.5 not separating confirms the result is
intensity/mechanism-dependent, which is exactly what the sweep will map.

**Next (Track-B-now = the project):** (1) extend `run_sweep.py` with
`--env/--mechanism` axes; (2) run mechanism × intensity × agent
{mlp, frame-stack k, lstm} × seeds — locate each mechanism's separation band;
(3) implement the Bayes-optimal filter (Kalman for noise/decay, particle for
mask/drift) and report the optimality gap; (4) figures + table + report. The
dungeon stays in the repo as a one-paragraph motivating illustration only.

### Noise sweep results (2026-12-07) — the first real finding

Scoped noise sweep complete (3 agents × intensity {0,1,2,3,4} × 2 seeds × 80k,
50 eval eps each; `results/results.csv`, fig `results/figures/beacon_noise_winrate.png`,
note `results/beacon_noise_findings.md`). Win-rate vs intensity, with the
Bayes-optimal ceiling:

| intensity | MLP | stack4 | LSTM | optimal | gap(best agent) |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| 1 | 1.00 | 1.00 | 0.88 | 1.00 | 0.00 |
| 2 | 0.93 | 1.00 | 0.92 | 0.99 | ~0 (stack4) |
| 3 | 0.77 | 0.89 | 0.72 | 0.97 | 0.08 (stack4) |
| 4 | 0.70 | 0.73 | 0.65 | 0.93 | 0.20 |

**Honest reading:** LSTM does NOT beat MLP here — at an equal 80k budget the
**bounded-window frame-stack (k=4) is the best learned agent**, and the LSTM is
the *worst* (likely undertrained — RecurrentPPO needs more samples, cf.
RESEARCH_DEFENSE T2 — and higher-variance; the smoke's LSTM>MLP was partly seed
luck). The robust, defensible headline is the **optimality gap**: every learned
agent falls increasingly short of the optimal filter as noise rises (0 → ~0.2–0.3
at the hard end). Caveats: only 2 seeds; LSTM budget not equalised for its slower
convergence. Next: (a) re-run LSTM at a larger budget to test the undertraining
caveat fairly; (b) run mask/decay/drift (where memoryless should break harder);
(c) write up around the gap, not a memory-wins race.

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
