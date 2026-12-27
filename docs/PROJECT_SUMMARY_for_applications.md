# Project summary for CVs and applications

> Updated 27 December 2026. Put these in your own words, and be ready to explain every number. The earlier study is kept below.

## One line
I study when an AI agent's own written notes stop it from correcting a mistake, and which fix suits which model.

## In plain words
An agent sees a place badly, writes a wrong note, and comes back for a better look. If it reads the note first, it often repeats it. I measured when this happens: mainly when the *first look was poor*. Small models need their looks combined outside the model. A larger one improved when the note also said how clear the view was.

## CV bullets
- Showed on satellite and indoor pictures that two small vision-language models recover 13 to 26 accuracy points after a poor first view when they look *before* reading their own note.
- Compared two repairs across three open models; storing view quality with the note helped only the larger one (54% to 63%, narrow, repeat running).
- Published pass and fail rules before every run, and reported the ideas that failed, including my first hypothesis.

## One paragraph
AI agents increasingly keep written notes about what they have seen. I asked when those notes do harm. In three open vision-language models, reading one's own note before looking again wastes much of the second look, but mainly when the first look was poor. In two small models, combining looks outside the model recovered 13 to 26 points; this technique is known, and my contribution is showing when it is needed. A larger model instead improved when its note recorded how clear the view was, a result I am now repeating on new photos. I fixed the rules before each test and publish the failures.

## Say this in interviews
- **Not new:** models trusting text over pictures, writing notes independently, reliability scores on memories, adding up evidence over views.
- **What I add:** first-view quality as the condition, and a comparison of fixes across models.
- **Weak points:** artificial damage, multiple-choice answers, one larger model, no real robot, not peer reviewed. One no-harm check landed on its limit, so I do not call the method confirmed.
- **How it was built:** say openly which parts an AI assistant helped with, following each programme's rules.

---

# Earlier study: agents and models under damaged observations

*Written 13 December 2026. One later addition: the damage check built on this work failed its confirmation test.*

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
- **Track E — a RAG robustness harness (v1):** a separate, pip-style package that
  carries the same methodology to LLM retrieval. It injects six controlled
  retrieval-degradation knobs (noise, distractors, contradiction, staleness,
  position, missing-gold), scores answers against an **oracle-retrieval ceiling**,
  and reports per-seed CIs plus how much of the gap a cheap mitigation recovers.
  Runs fully offline with a simulated generator (reproduces lost-in-the-middle,
  dilution, knowledge-conflict and abstain-vs-hallucinate); a real dataset and
  model plug in via a documented interface. *Honest status: now run against real
  hosted models on SQuAD2 — gemini-3.5-flash-lite at n=200 (hedges: 100%
  abstention on unanswerable) and command-a at n=20 (confidently blind). The
  confidently-blind exemplar is still small-n; a larger run is the open item.*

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
- Extended the methodology to LLMs with a **model- and pipeline-agnostic RAG
  robustness harness** (six retrieval-degradation knobs, oracle-ceiling gap,
  mitigation recovery, CIs) that runs offline and accepts any real retriever/model.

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
seed-level confidence intervals. I have begun carrying the same
degradation × memory × optimal-reference methodology to retrieval-augmented
generation under degraded retrieval — a current, practically important setting —
with a working model- and pipeline-agnostic harness (six retrieval-degradation
knobs scored against an oracle-retrieval ceiling); connecting it to a real dataset
and model is the immediate next step.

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
The identical lens — degradation knobs × memory/strategy × an optimal/reference
ceiling — is already being applied to **RAG under degraded retrieval**. A v1
harness is built (`track_e/`, design doc `docs/TRACK_E_rag_degradation.md`): it
measures how answer quality falls as retrieved evidence is made noisy,
contradictory, stale, mis-positioned, or missing, against an oracle-retrieval
ceiling, and how much of the gap a cheap mitigation recovers. It currently runs
offline with a simulated generator. The immediate next steps are: (1) plug in a
real generator (any LLM API) via the provided interface, (2) load one real QA
dataset with gold passages (e.g. NaturalQuestions / HotpotQA), and (3) a prior-art
check (Lost-in-the-Middle, RGB, Self-RAG, CRAG) before any write-up. This moves the
same methodology from toy RL to a problem AI teams care about today.
