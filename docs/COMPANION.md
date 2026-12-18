# A plain-language companion: what this study is doing, why, and what else it could be

This is the "understand it with your own brain" guide. The formal write-up is
[`docs/REPORT.md`](REPORT.md); this file is slower and more intuitive. For each
piece it answers four questions:

1. **What** are we actually measuring?
2. **Why** does it come out the way it does (the intuition, not just the number)?
3. **What else** could be happening / what are the alternative explanations?
4. **How else** could we have done it (and what we'd try next)?

---

## 0. The one idea tying everything together

Every machine-learning system is, under the hood, making a bet and reporting how
sure it is. The question this whole project asks is narrow and, I think,
important:

> **When the input gets worse, does the system's *confidence* fall at the same
> rate as its *correctness*?**

If yes, the system is "honest under stress": when it starts failing, it also
starts hedging, and a human (or a downstream system) gets a warning. If no, the
system is *confidently wrong* — it fails silently, which is the dangerous kind of
failure, because nothing downstream knows to stop trusting it.

We test this in three completely different settings so the finding can't be a
quirk of one task:

| | what degrades | the "right answer" to compare against |
|---|---|---|
| **RL (Track B)** | a sensor reading gets noisy / disappears | a provably optimal filter (Kalman) |
| **Vision (Track C)** | an image gets corrupted (cloud, blur, noise) | the clean-image accuracy |
| **RAG (Track E)** | the retrieved document is wrong / missing | whether the model should answer or abstain |

The headline across all three: **the confidence does *not* keep pace with the
correctness, and the obvious cheap fix for it is, in every case, either not
enough or actively backfires.** That second half is the interesting part.

---

## 1. Track B — reinforcement learning and memory

### What
An agent has to find a fixed target. It gets its own exact position plus a
*degraded* reading of where the target is. We try four "brain types":
- **MLP** — no memory, sees only the current frame.
- **Frame-stack** — sees the last 4 frames (a short sliding window).
- **LSTM** — a recurrent net that can *in principle* remember arbitrarily far back.
- **Transformer** — attention over the last 16 steps.

We score each against the **Bayes-optimal filter** — the mathematically best
possible way to combine noisy readings over time. So we don't just say "agent got
0.6"; we say "agent got 0.6 out of an achievable 1.0 — it left 0.4 on the table."
That leftover is the **optimality gap**.

### Why it comes out the way it does
Two regimes:
- **Filtering** (the reading is always there, just noisy): the short 4-frame
  window *wins*. The LSTM and Transformer, despite more theoretical memory, do no
  better. **Why:** when the signal is available every step, you don't need to
  remember the distant past — you just need to average out recent noise, and a
  4-frame window already does that. Extra memory is capacity you're paying to
  train but the task never rewards using it.
- **Retention** (the reading is hidden for H steps — a "blackout"): now you
  *must* remember the last good reading across the gap. Here only the Transformer
  keeps performing once the gap is longer than the frame-stack's window. The
  LSTM, which *could* remember, doesn't — under this training method (PPO) it
  never learns the "latch and hold" behavior.

The depth analysis ([`results/track_b_horizon/`](../results/track_b_horizon/))
puts both on one axis — *how far back must you remember?* The optimality gap
grows smoothly with that required horizon, and the architecture that minimizes it
switches from frame-stack to Transformer right at the window's edge (H=8).

### The one-sentence lesson
**"More memory capacity" is not what buys reliability — matching the architecture
to how much memory the task actually demands is.** Capacity ≠ usable memory.

### What else could be happening (alternative explanations)
- *Maybe the LSTM just needs more training?* We gave it ~2.7× the budget of the
  winning agents; it still didn't win. So "undertraining" is largely ruled out —
  but not 100%: a different optimizer, a larger LSTM, or a non-PPO algorithm
  (e.g. off-policy, or a dedicated memory objective) might unlock it. That's an
  honest open door, not a closed case.
- *Maybe the task is too simple to need real memory?* Partly — it's a static
  target. A *moving* target, or one requiring you to combine several past
  readings, would stress memory differently and might favor recurrence.

### How else we could do it
Test on an existing public POMDP benchmark (POPGym — we did a first check, and the
ordering held) instead of a home-built environment; try a moving target; try a
memory-specialized algorithm rather than vanilla PPO.

---

## 2. Track C — vision under corruption

### What
A small image classifier (a from-scratch ResNet) labels satellite land-cover
(EuroSAT: forest, river, residential, …). We corrupt the images four synthetic
ways (simulated cloud, lower resolution, dropped color bands, noise) and seven
*real* standard ways (EuroSAT-C: motion blur, JPEG artifacts, gaussian noise, …),
and we watch two numbers: **accuracy** (is it right?) and **ECE / confident-error
rate** (when it's wrong, is it still confident?).

### Why it comes out the way it does
Clean accuracy is 0.973. Under heavy corruption, accuracy falls toward chance
(~0.09) — *but the model keeps assigning ≥0.9 confidence to ~91% of the images it
gets wrong.* That's the "confidently blind" result.

**Why does this happen?** A network trained only on clean data learns features
that happen to produce sharp, high-confidence outputs. Corruption pushes the
input into a region the network never saw, but the final softmax still produces a
peaked distribution — the model has no mechanism that says "this input looks
unlike my training data, so I should be unsure." Confidence is computed from the
*shape* of the output, not from any genuine notion of familiarity. So confidence
and correctness come apart.

We also confirmed this is **not an artifact of a tiny model**: a much smaller CNN
showed the same pattern. It's a property of the *task + the degradation*, not the
backbone.

### The cheap fix, and why it fails
**Temperature scaling** is the standard cheap calibration fix: after training, you
divide the logits by a single learned number T to soften overconfident outputs.
It works beautifully *on clean data* (ECE 0.013 → 0.008). But under corruption it
does essentially nothing (gaussian_noise ECE 0.748 → 0.756 — slightly *worse*).

**Why:** temperature scaling is fit on clean validation data, so it only learns
"how overconfident am I on data like training?" Corruption is a *different*
distribution; the single number that fixed clean overconfidence has no reason to
fix the (different, larger) overconfidence under shift. One global knob can't
track a problem that changes with the input.

### What else could be happening
- *Maybe better training (data augmentation with corruptions) would fix it?*
  Probably helps a lot — but then you're only robust to the corruptions you
  trained on; a *new* corruption would likely break it again. The deeper issue
  (no notion of familiarity) remains.
- *Maybe a bigger / pretrained model is calibrated?* Larger pretrained models are
  somewhat better calibrated, but the literature shows they still degrade under
  distribution shift. Our small-model result is an honest lower bound, not the
  whole story.

### How else we could do it
Approaches that *do* track input familiarity: deep ensembles (disagreement = a
real uncertainty signal), test-time augmentation, temperature that adapts to the
input, or explicit out-of-distribution detectors. Each costs more than one scalar
— which is exactly the point: honesty under shift isn't free.

### Generality check (Track C on a second dataset)
We re-ran the identical pipeline on **RESISC45** (45 aerial-scene classes, a
different sensor and resolution than EuroSAT's 10) with its own RESISC45-C
corruptions. Clean accuracy **0.727 ± 0.005** (chance 0.022), clean ECE 0.072.
The headline shape **reproduces**: under severe degradation the model stays
confident while it is wrong (worst-case ECE 0.960, confident-error rate 0.988),
and a clean-fit temperature cannot repair it.

But the real-corruption numbers tell a **sharper** story than "it just
generalizes," and this is the honest and more useful finding. On the seven real
RESISC45-C corruptions the behaviour **splits by how much the corruption actually
destroys the signal**:

- **Mild corruptions** (gaussian_noise 0.707, motion_blur 0.713, jpeg 0.725,
  spatter 0.674, impulse 0.653) barely dent accuracy — and there calibration
  *holds* and temperature scaling even *helps* (e.g. motion_blur ECE 0.065 → 0.022).
- **Severe corruptions** (pixelate 0.154, contrast 0.352) collapse accuracy — and
  *only there* does confident blindness appear and temperature scaling fail or
  backfire (pixelate ECE 0.534 → 0.599, confident-error 0.797).

So the phenomenon is **not** "models are confidently blind under any shift"
(that would just be re-stating Ovadia et al.). It is tighter: **confident
blindness tracks true information loss — it switches on precisely in the
high-information-loss regime, and that is exactly the regime standard
recalibration cannot fix.** That refinement is what motivates Stage 1: a
label-free detector should fire *only* in that regime, and the mild/severe split
above is a built-in test for whether it does. Full numbers and caveats:
`results/track_c_depth_resisc45/summary.md`.

> Caveat: still two datasets, both remote-sensing, both from-scratch CPU-small
> backbones; *which* corruption counts as "severe" is dataset-dependent (pixelate
> is catastrophic on RESISC45 but not the worst axis on EuroSAT). A non-EO dataset
> (Stage 2) is needed before claiming the split is domain-general.

---

## 3. Track E — retrieval-augmented LLMs and abstention

### What
A language model answers questions using a retrieved passage. We build two kinds
of question: *answerable* (the passage contains the answer) and *unanswerable*
(the answer was removed and a tempting-but-wrong distractor left in). We give it
two prompts: a plain one, and one that explicitly says "it's OK to say you don't
know." We measure whether it correctly *abstains* on the unanswerable ones.

### Why it comes out the way it does
Cohere's model, with the plain prompt, is **wrong on 100% of unanswerable
questions** — it fabricates an answer from the distractor every time. Add the
one-line "you may abstain" instruction and it abstains correctly 100% of the time,
with no loss on answerable questions. **Why:** the model is capable of knowing the
passage doesn't contain the answer; the plain prompt just doesn't give it
*permission* to act on that, so it does what its training biases it toward —
producing a fluent answer. The instruction unlocks a behavior it already had.

But the *same* instruction given to Gemini — which already abstained correctly by
default — makes it **over-cautious**: it now also abstains on some *answerable*
questions, and its answerable accuracy drops (0.82 → 0.72). **Why:** Gemini didn't
need the nudge, so the extra "it's fine to decline" pressure tips it toward
declining when it shouldn't.

### The one-sentence lesson
**The fix is model-specific.** The cheap intervention (a prompt line) rescues one
model and harms another. There is no universal "add this and it's calibrated."

### What else could be happening
- *Maybe it's just these two models?* Very likely other models fall on a spectrum
  between them. The honest claim is small-n (two complete models, 20 items × 3
  seeds) — enough to show the *qualitative* split (fix helps vs. hurts), **not**
  enough to rank models or trust small accuracy differences. (A third model,
  gpt-oss, was quota-halted mid-run and is excluded.)
- *Maybe the distractor is unrealistically tempting?* Possibly — a milder
  distractor might lower the 100% fabrication rate. The *direction* (plain prompt
  under-abstains) is the robust part.

### How else we could do it
More items and more models for real statistics; confidence thresholds from the
model's own token probabilities instead of a prompt; a verifier step that checks
the answer against the passage before returning it.

---

## 4. Why the three connect — and why we're careful about it

The temptation is to say "we built one reliability score across RL, vision and
LLMs." We deliberately **don't**, because the three use non-comparable metrics
(win-rate vs. an optimum; image accuracy + ECE; answer/abstain rates). Averaging
them would be a fake number.

What *is* real is the **shared shape** and the **shared lesson**:
- shape: performance falls under degradation while the confidence signal lags.
- lesson: the cheap fix (more capacity / clean-data recalibration / one prompt) is
  insufficient or double-edged in every case. Reliability under shift has to be
  matched to the specific failure mode and *checked under shift*, not assumed.

The cross-modal figure normalizes each axis to 0–1 **only to overlay the shapes**,
and the report-card keeps each modality in its own units. That restraint is the
honest-framing discipline of the whole project: we'd rather claim less and have it
be true.

---

## 5. The biggest honest limitations (read these before believing anything)

- **Single instantiations.** One RL environment family, one (soon two) vision
  datasets, one RAG task. These are *diagnostics*, not benchmarks.
- **Small scale by necessity.** Everything is CPU-only, from-scratch, modest
  seeds. That bounds absolute numbers (e.g. vision accuracy), though not the
  *shape*, which is the object of study.
- **Statistical power varies.** Track B's headline axes rest on ≥5 seeds; the
  retention crossover is a consistent *direction*, not a per-horizon significance
  test. Track E is small-n — trust its big categorical effects, not its small
  accuracy gaps.
- **The cross-modal link is qualitative.** Asserted as a shared shape, on purpose.

If someone pushed back hard, the strongest version of their critique is: *"each
pillar individually is a known phenomenon."* True — overconfidence under shift,
frame-stacking beating LSTMs, LLM over-/under-abstention are each known. The
contribution here is (a) measuring each against a *stated ceiling* rather than in
isolation, (b) showing the *same shape and the same 'cheap-fix-fails' structure*
across all three with one honest-reporting standard, and (c) a fully reproducible
spine so every number is checkable.

---

## 6. If there were more time / compute (the roadmap your brain might want)

- **Train-time robustness for vision**: does corruption-augmented training fix
  calibration, or just move the blind spot to unseen corruptions?
- **Ensembles / OOD detection**: do methods that model *familiarity* restore the
  confidence–correctness link where temperature scaling can't?
- **Track B beyond PPO**: can a different algorithm make the LSTM actually use its
  memory, or is this fundamental to model-free recurrence?
- **Track E at scale**: many models × many items, to turn the qualitative
  "model-specific" claim into a quantitative map of who needs which intervention.
- **A real cross-modal test**: instead of overlaying shapes, design a *single*
  task expressible in all three modalities — the hard, honest version of the
  synthesis.

---

### A tiny glossary (plain words)
- **Optimality gap**: how far below the best-possible score an agent is. Small gap
  = little left on the table.
- **Calibration / ECE**: do the model's confidences mean what they say? If it says
  "90% sure" on 100 cases, it should be right ~90 times. ECE measures the mismatch.
- **Confident-error rate**: of the times the model is *wrong*, how often was it
  nonetheless ≥90% confident? High = dangerous silent failure.
- **Temperature scaling**: a one-number post-hoc knob to soften overconfident
  outputs; cheap, and fit on clean data.
- **Abstention**: the model declining to answer ("I don't know") instead of
  guessing — the right move when the input doesn't support an answer.
- **Distribution shift**: the input at test time looks different from training
  data (here: because it's degraded). The recurring villain of the whole study.
