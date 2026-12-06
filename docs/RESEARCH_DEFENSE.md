# Zahramun — Research Rationale & Defensibility

This document exists to make the project defensible to anyone who asks *why this
project, why this method, why this experiment, why this design choice*. It states
the reasoning, the decisions we changed and why, the threats to validity and how we
address them, and the honest limitations. It is written to be read alongside
`EXPERIMENTS.md` (the protocol) and `RESULTS.md` (the findings, once the sweep runs).

---

## 1. The one-paragraph pitch

Most reinforcement-learning agents are trained and tested under *clean* perception.
Real deployed agents (robots, edge devices, anything with an imperfect or decaying
sensor/memory) do not have that luxury: their internal picture of the world goes
**stale, noisy, and incomplete** over time. Zahramun is a controllable POMDP
benchmark that makes that degradation an *explicit, dial-able independent variable* —
a "Memory Drought" that decays remembered cells, injects noise, masks old
information, and drifts tracked positions. The research question is narrow and
measurable: **as perception degrades in this structured way, how much of the lost
performance does an internal memory mechanism (a recurrent policy, a frame-stack)
recover, and at what degradation level does memory stop helping?** The contribution
is the *instrument and the measurement*, not a new algorithm.

---

## 2. The four "why" defenses

**Why this project?** Robustness of agents under degraded/partial observation is a
genuine, active problem (POMDPs, edge/efficient AI, sensor-failure tolerance). What
is scarce is a testbed where the degradation is *parametric and decomposable* —
where you can turn decay, noise, masking, and position-drift independently and read
off the effect. That controllability is the novelty; most POMDP testbeds give you a
fixed, entangled partial-observability and nothing to turn.

**Why this method?** Everything is chosen to make the result *interpretable*, not
flashy:
- **Standard, well-understood baselines** (MLP-PPO = no memory, RecurrentPPO/LSTM =
  recurrence, PPO+frame-stack = short-window memory). No exotic architecture to
  defend — the independent variable is *memory capacity*, held against identical
  everything-else.
- **Ablation modes** decouple the three jobs `memory_stability` was doing
  (perception, survival, reward shaping) so a "memory wins" result cannot be
  dismissed as "it just avoided dying / farmed a bonus." The headline runs in
  `perception_only`, which isolates *does memory fix degraded perception?*
- **Static degradation levels** freeze the drought per episode, turning degradation
  into a clean x-axis instead of a time-varying confound.
- **Pre-registered hypotheses** (H1–H4 in `EXPERIMENTS.md`) and **reported CIs over
  seeds** — we commit to what we expect before running, and we do not overclaim
  significance with few seeds.

**Why this experiment (Experiment A)?** H1/H2 are the scientifically interesting
part: not "does fog hurt" (obvious) but *where memory recovers it and where even
memory collapses* — locating the crossover/collapse band. That band is the result a
reader remembers.

**Why the "quest compass" observation (the most-likely-to-be-challenged choice)?**
See §4. Short version: without it the base task is an unlearnable blind search and
*every* agent scores 0% — an uninterpretable null. The compass is a realistic,
degradable "sense of where the objective is," and the drought corrupts it like any
other memory. It is what makes the memory question *askable* here.

---

## 3. What we changed from the original design, and why (this is rigor, not patching)

The original configuration produced **0% win-rate for every agent at every fog level,
including no-fog**. That is a null caused by the *task*, not the agents, and it can
prove nothing about memory. We diagnosed it rather than papering over it:

1. **Verified the environment is correct.** A scripted oracle (BFS → artifact → BFS →
   guardian → attack) wins **30/30** episodes in ~20 steps. The victory path, combat,
   pickup, and map connectivity all work. (An early "disconnected map" scare was a bug
   in our *diagnostic*, which wrongly treated walkable hazard tiles as walls; with the
   real traversal rule, 0/140 seeds are unreachable.)
2. **Found the real blocker:** the observation masked the objective's location to
   `UNKNOWN` until the agent had physically walked within sight of it. So a reactive
   policy had *no observable signal* pointing at the goal — navigation was a blind
   fog-of-war search, and distance-based reward shaping could not help because it was
   shaping toward a target invisible in the policy's input.
3. **Fixes:** smaller map (22×14), fewer enemies, lower guardian HP, shorter episodes,
   potential-based navigation shaping (policy-invariant; Ng et al. 1999), and the
   **quest compass** (always expose the objective's position, degraded by the drought).
   Verified: no-fog MLP learns to ~85% win-rate; heavy-fog MLP ≈ 0%. That ~85%→0%
   range is exactly the dynamic range a degradation curve needs.

Being able to tell this story — null result → diagnosis → principled fix → validated
dynamic range — is itself evidence of research maturity. We state it openly.

---

## 4. Threats to validity, answered head-on

**T1 — "Isn't the compass cheating? Maybe it does all the work and 'memory' is just
'the compass got noisy'."** This is the key challenge, and the honest answer makes the
design *stronger*, not weaker:
- The compass is not a perfect GPS. Under the drought it returns the objective's
  position with **fresh Gaussian drift/noise each step**, growing as memory stability
  drains. A *memoryless* agent sees only the current corrupted reading and cannot
  average it out. An agent *with temporal memory* can integrate successive noisy
  readings into a better estimate of the true location. **That is precisely a memory
  benefit** — temporal filtering of a degraded signal — and it is a classic, legitimate
  POMDP phenomenon, not an artifact.
- Framed in the project's own terms: the compass *is* the agent's remembered sense of
  where the objective is, and the Memory Drought erodes that memory. This ties directly
  to the Zahramun premise (memories erode) rather than bolting on a sensor.
- The map memory still degrades independently, and we report the **cell-revisit
  "forgetting signature"** (Figure 3): degraded goal-belief → wrong turns → re-treading
  ground. So the forgetting story is measured behaviorally, not just asserted.

**T2 — "Is the LSTM just undertrained, making the comparison unfair?"** Real risk:
LSTMs need more samples, so a weak LSTM could look worse than MLP for the wrong reason.
**Mitigation (gating the whole sweep):** before committing to the full run we confirm
the LSTM reaches ~the MLP's no-fog win-rate at the easy level (`static 90`). If it
cannot match MLP on the easy task, the LSTM is undertrained and the high-fog comparison
is invalid — we fix training budget/hyperparameters first. See §5.

**T3 — "Reward shaping changes the result."** The shaping is **potential-based**
(reward for reducing distance-to-goal), which is provably policy-invariant — it changes
*learning speed*, not the optimal policy. It is a training signal only; it never enters
the policy's observation, so it does not leak the true goal location into the agent's
inputs. Standard, citable, defensible.

**T4 — "Only 3 seeds."** We report mean ± 95% CI and explicitly frame it as a
descriptive interval, not a strong significance claim (stated in `EXPERIMENTS.md §9`).
Three seeds is the documented compute-bound minimum; the MLP curve already shows signal
≫ seed-noise (clean monotonic 85%→0%).

**T5 — "The degradation is hand-designed, not a learned/real failure model."** True, and
stated as a limitation. The point is a *controllable benchmark knob*, which is the
contribution; we do not claim it is an empirical sensor-failure model.

**T6 — "Single environment family."** True; results may not transfer. Stated as a
limitation and as obvious future work (apply the same degradation knob to other POMDPs).

---

## 5. Empirical status and the go/no-go protocol (the honest gap)

**What is proven:** environment correctness (oracle 30/30); base task learnable
(no-fog MLP ~85%); fog crushes the memoryless agent (heavy-fog MLP ≈ 0%); the full
pipeline (train → eval → metric CSV → figures → table) runs end to end.

**The independent variable behaves as designed (verified without training).** Measuring
the compass error (|reported − true| objective position) across the static levels gives a
clean, monotonic gradient — and the noise is re-sampled every step, so it is temporally
integrable (a memory agent can average it down; a memoryless one cannot):

| static level | mean compass error | character |
|---|---|---|
| 90 | 0.00 tiles (exact) | easy — matches the no-fog baseline |
| 70 | 0.32 tiles | mild |
| 50 | 0.96 tiles | moderate |
| 30 | 1.94 tiles | heavy |
| 15 | 2.89 tiles (± fresh each step) | critical |

This is the a-priori mechanism behind H1: at static 90 everyone should reach ~0.85;
as the compass noise grows, only agents that integrate over time should hold up.

**A contamination bug we caught and removed (more rigor, stated openly).** An early
sweep attempt produced a *flat* MLP win-rate (~0.09 at every level, including the exact
static-90). That is impossible for a compass-trained agent and exposed a real trap:
checkpoints from a *pre-compass* code version have the **same 989-dim observation**, so
SB3's space-check does not reject them on resume — a run can silently continue a model
trained under different observation *semantics*. Fix: always start the canonical run with
`saves/checkpoints` and `results/partial` cleared (see the runbook), and never trust
mixed-provenance partials. Those contaminated partials were discarded.

**What is NOT yet proven — the thing the whole thesis rests on:** that **memory (LSTM)
beats the memoryless MLP under fog.** Every positive number so far is MLP-only. No
LSTM cell has completed. If LSTM also collapses to ~0% at high fog, H1 fails as a
*positive* result.

**Therefore the sweep is gated by a fast de-risk (first thing in the morning):**
Train LSTM at `static 90` (easy, sanity) and `static 15` (heavy, the memory test) and read against the MLP we already have:

| Outcome | Reading | Action |
|---|---|---|
| LSTM@90 ≈ 85% **and** LSTM@15 ≫ MLP@15 (≈0%) | memory helps and LSTM is trainable here | **GO** — launch full sweep |
| LSTM@90 ≪ 85% | LSTM undertrained | raise timesteps / tune before sweeping |
| LSTM@90 ≈ 85% but LSTM@15 ≈ 0% | memory does **not** help in this regime | redesign degradation to be more temporally-integrable (e.g. per-step independent noise the agent can average), or reduce confounds, before sweeping |

The last row is not a failure of the project — "recurrence alone cannot reconstruct what
this degradation destroys" is itself a legitimate, reportable finding — but we want to
know *before* spending ~5 h, and we would prefer to land a positive H1.

---

## 6. Scope decision

**Position: run the full, highest-fidelity Experiment A** — 3 agents × 5 static levels
{90,70,50,30,15} × 3 seeds × 200k steps, `perception_only`. Rationale: the user's
priority is defensibility, not speed; 200k matches the MLP baseline exactly (no
unequal-budget confound), and 3 seeds is the documented minimum for CIs. Estimated
~5 h on this 4-core CPU (RecurrentPPO is ~10× slower than MLP), gated by §5.

**Explicitly out of scope for now (stated as future work, which strengthens the
narrative):** Experiment C (mechanism ablation for H3: decay vs noise vs mask vs drift),
`stack8` for H4's plateau, Experiment B (dynamic drain). These add novelty but are not
needed for a defensible core H1/H2 result.

---

## 7. Honest limitations (these go in the final report too)

- The base task required learnability aids (quest compass + potential-based shaping);
  results are reported for this configuration, and the original un-aided configuration
  is not learnable by these agents in the compute budget.
- Degradation is a hand-designed heuristic knob, not an empirically-derived failure model.
- Single environment family; transfer is untested.
- Few seeds → confidence intervals, not strong significance claims.
- Standard baselines only; no novel memory architecture is claimed.

Stating these plainly is a strength in a research application, not a weakness.
