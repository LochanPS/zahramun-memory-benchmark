# Project Summary — for CV, hiring, and academic applications

> Ready-to-paste summaries at several lengths, plus honest talking points for
> interviews. Written 2026-12-13. Uses accurate, non-inflated framing on purpose
> (see "Honest positioning" — it reads as *more* credible, not less).

---

## Project in one line
A controlled benchmark and empirical study of **how reinforcement-learning agents
cope when their observations degrade in structured ways** — measured not just in
absolute reward but as the **gap to the Bayes-optimal estimator** — and a finding
that cleanly separates two different "memory" demands (filtering vs retention),
validated on an independent public benchmark.

## The core idea (plain language)
An agent is doing a task while the information it receives about the world gets
corrupted — noised, randomly dropped, going stale, drifting, or cut out entirely
for a stretch. Different "memories" (no memory, a short sliding window, an LSTM, a
Transformer attention window) should cope differently. Rather than only asking
"which agent scores higher," we compute the **mathematically optimal** way to use
the degraded information (a Kalman/particle filter) and measure **how far each
agent falls short of that optimum** — the *optimality gap*. That reference is the
methodological backbone most eval work omits.

## What was actually built and run
- **A POMDP environment** (static-target localization) with **five degradation
  mechanisms**: additive noise, random masking/dropout, staleness decay, biased
  drift, and a contiguous **blackout** (retention-horizon gap).
- **Four agent "memory" types** compared at matched training budgets: memoryless
  MLP, frame-stacking (4-frame window), LSTM (recurrent PPO), and a **Transformer
  with a 16-step attention window**.
- **Analytic optimal-estimator ceilings** (Kalman filter; particle filter for the
  nonlinear drift case) giving a per-condition **optimality gap**.
- **External-validity replication on POPGym** (a standard POMDP benchmark):
  RepeatPrevious at recall horizons k=4/32/64 (retention) and
  Position-Only CartPole, clean and noisy (filtering).
- **Reproducible, resume-safe experiment orchestration**: isolated per-condition
  result files, seed control with confidence intervals, and a distributed sweep
  run across parallel cloud containers with checkpointing that survives restarts.

## Headline findings (honest)
1. **Two distinct memory demands, cleanly separated.**
   - *Filtering* (noise/mask/decay/drift): a **short bounded window is enough** —
     frame-stacking matches or beats LSTM and Transformer. Long/deep memory does
     **not** help here.
   - *Retention* (blackout / long recall): a **crossover** — within the window a
     short stack wins, but **beyond it only the Transformer's attention window
     retains** the needed information; the LSTM fails to learn the long-horizon
     "latch" under PPO at feasible budgets.
2. **Recall capacity ≈ window length** — confirmed independently on POPGym:
   k=4 is solved by any ≥4-step window; k=32 and k=64 are beyond every bounded
   window, and only true long memory could close them.
3. **Under observation noise, more memory can *hurt*:** on noisy CartPole a short
   window did best and a longer attention window did *worse* — extra context
   dilutes rather than denoises.
4. **Optimality-gap framing** turns "model A beats B by x%" into "A leaves y% of
   the achievable-by-optimal performance on the table," which is far more
   diagnostic.

## Skills this demonstrates (for a CV / interview)
- **Experimental rigor:** controlled factorial design (degradation × memory ×
  intensity), seed/CI discipline, an analytic optimal baseline.
- **RL & sequence models:** PPO, recurrent PPO (LSTM), a custom Transformer
  feature-extractor, POMDPs, Kalman/particle filtering.
- **Research engineering / MLOps:** Gymnasium + Stable-Baselines3 + sb3-contrib +
  PyTorch; reproducible, resume-safe distributed sweeps; multi-container
  orchestration with checkpointing and failure recovery; CPU-budget-aware design.
- **Scientific honesty:** explicit prior-art positioning, separating
  budget-robust claims from budget-limited ones, refusing to overclaim.

---

## Paste-ready: résumé bullets (tightest)
- Designed and ran a controlled RL benchmark measuring how agents cope with five
  types of observation degradation, scored against the **Bayes-optimal estimator**
  (optimality gap), across four memory architectures (MLP / frame-stack / LSTM /
  Transformer).
- Showed that **filtering and retention are distinct memory demands** — a short
  window suffices for filtering, while only attention retains information past its
  window on long-recall tasks — and **replicated the result on the public POPGym
  benchmark**.
- Built **reproducible, resume-safe distributed sweeps** across parallel cloud
  containers with seed/CI control and restart recovery; stack: Gymnasium, SB3 /
  sb3-contrib, PyTorch.

## Paste-ready: one-paragraph (SOP / application)
I designed and executed a controlled empirical study of how reinforcement-learning
agents degrade when their observations are corrupted in structured ways (noise,
dropout, staleness, drift, and contiguous blackout). Rather than ranking agents by
reward alone, I derived the Bayes-optimal estimator for each condition
(Kalman/particle filtering) and measured each agent's *optimality gap*, comparing
memoryless, frame-stacking, recurrent (LSTM), and Transformer-attention policies at
matched budgets. The study cleanly separates two often-conflated notions of
"memory": a short bounded window is sufficient for *filtering* noisy observations,
whereas *retention* across a blackout requires genuine long-range memory — a
crossover I then reproduced on the public POPGym benchmark (recall capacity tracks
window length; under observation noise, additional memory can even hurt). I built
the supporting infrastructure as reproducible, resume-safe distributed sweeps with
seed-level confidence intervals. The next phase applies the same
degradation × memory × optimal-reference methodology to retrieval-augmented
generation under degraded retrieval, a current and practically important setting.

## Paste-ready: technical abstract (workshop-style)
We study partially observed control under structured observation degradation. In a
localization POMDP we vary five degradation mechanisms (additive noise, i.i.d.
masking, staleness decay, biased drift, and contiguous blackout) and four policy
memory classes (memoryless, frame-stack, LSTM, windowed Transformer) at matched
training budgets, scoring each against an analytic Bayes-optimal estimator to
report an optimality gap. We find a clean dissociation between *filtering* demands,
for which a short bounded window is sufficient and deeper memory yields no benefit,
and *retention* demands, for which only memory exceeding the recall horizon
succeeds; under PPO the LSTM fails to learn the long-horizon latch at feasible
budgets. We reproduce the window-capacity relationship on POPGym (RepeatPrevious,
k∈{4,32,64}) and show on noisy Position-Only CartPole that excess memory can
degrade filtering. We release the benchmark and a resume-safe evaluation harness.

---

## Honest positioning (say this in interviews — it builds trust)
- This is a **measurement / benchmark contribution**, not a new architecture or a
  state-of-the-art result. Its value is a reusable tool, a clean controlled result,
  and the optimality-gap methodology.
- **Prior art exists** (POPGym, bsuite, Memory-Gym, and the broader POMDP-memory
  literature). The differentiators are the **analytic optimal-estimator reference**
  and the **explicit filtering-vs-retention dissociation**, not the raw observation
  that memory matters.
- Claims are split into **budget-robust** (window length ≈ recall capacity — holds
  regardless of compute) and **budget-limited** (the LSTM's failure to latch is
  reported as "did not learn within budget," not "cannot").
- Realistic framing of impact: a credible **workshop paper + usable open-source
  benchmark**, and a strong demonstration of rigorous empirical method — not a
  breakthrough, and honest about that.

## Where it goes next (shows research direction)
Apply the identical lens — degradation knobs × memory/strategy × an
optimal/reference ceiling — to **RAG under degraded retrieval**: measure how answer
quality falls as retrieved evidence is made noisy, contradictory, stale,
mis-positioned, or missing, against an oracle-retrieval ceiling, and whether a cheap
mitigation closes the gap. This moves the same methodology from toy RL to a problem
AI teams care about today. (Design doc: `docs/TRACK_E_rag_degradation.md`.)
