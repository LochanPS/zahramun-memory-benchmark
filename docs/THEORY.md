# Theory: why information loss produces *confident* blindness, and why one knob can't fix it

This note gives the formal spine under the empirical cross-modal law
([`results/synthesis/crossmodal_law.md`](../results/synthesis/crossmodal_law.md)).
It makes three claims precise and proves the two that can be proved, states the
assumptions honestly, and points at the exact toy
([`results/theory/toy_temperature.md`](../results/theory/toy_temperature.md)) that
confirms them.

The thesis in one line: **removing task-relevant information from a system's input
lowers the achievable competence, a calibrated system's confidence is *obliged* to
fall with it, and the cheap post-hoc fix (a single global temperature) is provably
unable to repair the resulting miscalibration when the information loss is
heteroscedastic.**

Notation. Inputs $X$, label $Y\in\{1,\dots,k\}$, a predictor $f$ that outputs a
distribution $\hat p(\cdot\mid \tilde x)$ over labels from a (possibly degraded)
observation $\tilde X$. Its *prediction* is $\hat y=\arg\max_c \hat p(c\mid\tilde x)$
and its *confidence* is $\hat c(\tilde x)=\max_c \hat p(c\mid\tilde x)$.

---

## 1. Degradation is a channel, and the data-processing inequality bounds competence

Model degradation as a channel applied to the input: $\tilde X = D(X)$, where $D$
is a (possibly stochastic) map whose randomness is independent of $Y$ given $X$.
Then

$$Y \longrightarrow X \longrightarrow \tilde X$$

is a Markov chain, and the **data-processing inequality (DPI)** gives

$$I(\tilde X; Y)\ \le\ I(X;Y).$$

Information about the label can only be *destroyed* by degradation, never created.
This is the exact sense in which "information loss" is a real, one-directional
quantity rather than a metaphor — the vision cloud mask, the removed gold passage,
and the sensor blackout are all instances of $D$.

**Competence is bounded by the surviving information.** Write $e^\*(\tilde X)$ for
the Bayes (minimum achievable) error from $\tilde X$. Fano's inequality states

$$H(Y\mid \tilde X)\ \le\ H_b\big(e^\*\big) + e^\*\,\log_2(k-1),$$

with $H_b$ the binary entropy. Since $H(Y\mid\tilde X)=H(Y)-I(\tilde X;Y)$, lowering
$I(\tilde X;Y)$ **raises** $H(Y\mid\tilde X)$, which forces the right-hand side up,
i.e. forces the Bayes error $e^\*$ **up** (the RHS is increasing in $e^\*$ on
$[0,1-1/k]$). So the achievable-accuracy ceiling $1-e^\*(\tilde X)$ is a
non-increasing function of the information loss. No predictor reading only $\tilde
X$ can beat it. (In the toy of §4 this ceiling is computed exactly, not just
bounded.)

---

**What this does not say.** The inequality bounds information about the *label* $Y$. It
does not bound how well a system can detect *that* its input was degraded: if $S$ is the
damage level, $I(\tilde X;S)$ can grow as $I(\tilde X;Y)$ shrinks. Heavy noise hides the
label and is itself easy to see. Nothing here rules out a damage-aware confidence fix; in
the toy of §4, the correct per-regime temperature brings shift ECE down to 0.015.

---

## 2. Proposition 1 — a calibrated predictor's confidence *must* fall with information loss

**Definition (top-label calibration).** $f$ is calibrated if, among inputs where it
reports confidence $\hat c=\gamma$, the fraction it gets right is $\gamma$, for all
$\gamma$. A standard consequence is that **mean confidence equals accuracy**:
$\mathbb E[\hat c(\tilde X)] = \Pr[\hat y = Y] =: \mathrm{acc}(f)$.

**Proposition 1.** For any predictor $f$ that reads only $\tilde X$ and is
top-label calibrated,

$$\mathbb E[\hat c(\tilde X)]\ =\ \mathrm{acc}(f)\ \le\ 1-e^\*(\tilde X),$$

and the upper bound is non-increasing in the information loss (§1). Consequently, as
$I(\tilde X;Y)$ decreases, a calibrated predictor's **mean confidence must
decrease**.

*Proof.* The equality is the calibration consequence above. The inequality is
$\mathrm{acc}(f)\le 1-e^\*$ because $e^\*$ is the Bayes-optimal error from the same
observation. The monotonicity of $1-e^\*(\tilde X)$ in the information loss is the
Fano argument of §1. $\qquad\blacksquare$

**The operational contrapositive (this is "confident blindness").** A system whose
expressed confidence does **not** fall as $I(\tilde X;Y)$ collapses is therefore
**necessarily miscalibrated**. Confident blindness is not an incidental bug of a
sloppy model; it is the *forced signature* of a model that keeps committing — keeps
emitting a peaked $\hat p$ — while the information its input carries about the answer
is draining away. The decoupling of confidence from competence under degradation is
mathematically obligatory for any system that does not re-estimate its confidence
from the degraded input's information content.

**Assumptions / honesty.** Perfect calibration is an idealization; real models are
only approximately calibrated, so the statement is that *to the extent a model is
calibrated* its confidence tracks the ceiling, and *departure from that tracking is
exactly measurable miscalibration* (what we report as ECE / confident-error rate).
Fano is a bound, not an equality, so §1 pins the direction of the ceiling, not its
exact value; the toy (§4) supplies the exact value in one solvable case.

---

## 3. Proposition 2 — a single global temperature cannot fix heteroscedastic information-loss miscalibration

Post-hoc **temperature scaling** rescales logits $z(\tilde x)\mapsto z(\tilde x)/T$
by one scalar $T>0$ fit on held-out (typically *clean*) data. It is the standard,
cheap calibration patch. We show it is structurally incapable of fixing the
miscalibration induced by information loss once that loss is *heteroscedastic* —
i.e. once the amount of calibration correction needed varies across inputs/regimes.

Work in the inverse temperature $\beta = 1/T$. For an input $\tilde x$ let
$\mathcal E(\tilde x,\beta)$ be the (local) calibration error after applying $\beta$,
and let $\beta^\*(\tilde x)=\arg\min_\beta \mathcal E(\tilde x,\beta)$ be the
**per-input optimal inverse temperature**. Because $\beta^\*(\tilde x)$ is a
minimizer, a second-order expansion around it has no linear term:

$$\mathcal E(\tilde x,\beta)\ =\ \mathcal E(\tilde x,\beta^\*(\tilde x)) + \tfrac12\,
C(\tilde x)\,\big(\beta-\beta^\*(\tilde x)\big)^2 + o\big((\beta-\beta^\*)^2\big),
\qquad C(\tilde x)=\partial^2_\beta \mathcal E\big|_{\beta^\*}\ \ge 0.$$

Assume the per-input floor $\mathcal E(\tilde x,\beta^\*)$ is negligible (a
well-specified calibrator can zero the *local* error at its own optimum) and drop
the remainder. The expected residual calibration error of a **single global**
$\beta$ is then

$$R(\beta)\ =\ \tfrac12\,\mathbb E_{\tilde X}\!\big[\,C(\tilde X)\,(\beta-\beta^\*(\tilde X))^2\,\big].$$

$R$ is a quadratic in the scalar $\beta$; minimizing it gives the best achievable
global temperature and its *irreducible* residual:

$$\beta_{\mathrm{opt}}=\frac{\mathbb E[C\,\beta^\*]}{\mathbb E[C]},\qquad
\boxed{\ \min_{\beta} R(\beta)\ =\ \tfrac12\,\mathbb E[C]\cdot \operatorname{Var}_{C}\!\big(\beta^\*\big)\ }$$

where $\operatorname{Var}_{C}(\beta^\*)=\dfrac{\mathbb E[C\beta^{\*2}]}{\mathbb E[C]}
-\Big(\dfrac{\mathbb E[C\beta^\*]}{\mathbb E[C]}\Big)^2$ is the
$C$-weighted variance of the per-input optimal inverse temperature.

**Proposition 2.** The residual calibration error of the *best possible* single
global temperature is lower-bounded by (a positive multiple of) the spread of the
per-input optimal temperatures:

$$\min_T \text{(residual calibration error)}\ \ge\ \tfrac12\,\mathbb E[C]\cdot
\operatorname{Var}_C(\beta^\*)\ \ge\ 0,$$

with equality to $0$ **iff** $\beta^\*(\tilde x)$ is constant $C$-almost-everywhere
(the *homoscedastic* case). Whenever information loss makes the required temperature
vary across inputs — the heteroscedastic case — one scalar provably cannot drive the
residual to zero.

*Proof.* The boxed identity is the minimum of a one-dimensional quadratic; it is the
classic Jensen/convexity gap (the variance is exactly the Jensen slack of the convex
map $\beta^\*\mapsto(\beta-\beta^\*)^2$ averaged under $C$). Non-negativity and the
equality condition are immediate from $\operatorname{Var}_C\ge 0$. $\qquad\blacksquare$

**Why it bites here specifically.** Temperature scaling is fit on *clean* data, so
it learns $\beta_{\text{clean}}\approx\beta^\*$ for the clean regime. Information
loss shifts $\beta^\*$ regime-by-regime (noisier inputs need a *cooler* model, i.e.
larger $T$, smaller $\beta$). The clean-fit scalar sits at one end of a spreading
distribution of $\beta^\*$ values; by Proposition 2 the residual it leaves grows
with that spread. A single number is a point; the correction the data requires is a
*function of the regime*. Escaping the bound requires a calibrator whose correction
varies with the input (input-dependent temperature, ensembles, OOD-aware
abstention) — which costs more than one scalar. That extra cost is the whole content
of the cross-modal "the cheap fix is not enough" finding.

**Assumptions / honesty.** (i) The quadratic step is a local (second-order) model of
the calibration-error surface; the *exact* statement holds for any error functional
convex in $\beta$ with a per-input minimizer, with the variance replaced by the
corresponding convexity gap, and the direction (residual $\ge$ a spread functional,
$=0$ iff homoscedastic) is unchanged. (ii) We assume the calibrator can zero the
local floor $\mathcal E(\tilde x,\beta^\*)$; if it cannot, the true residual is only
*larger*, so the lower bound still holds. (iii) "Per-input" can be coarsened to
"per-regime" (e.g. per noise level) without changing the argument — that coarsened
version is what the toy measures directly.

---

## 4. Empirical confirmation: the exact Gaussian-mixture toy

[`scripts/theory_toy.py`](../scripts/theory_toy.py) instantiates all of the above in
a setting where every quantity is computable rather than estimated. With $Y$ uniform
on $k=4$ classes and $X\mid Y\sim\mathcal N(\mu_Y,\Sigma)$, additive-noise
degradation gives the exact observation law $\tilde X\mid Y\sim\mathcal
N(\mu_Y,\Sigma+\sigma^2 I)$ — an explicit channel $D$ whose surviving information
$I(\tilde X;Y)$ and Bayes ceiling are known in closed form / by Monte-Carlo.
Results ([`results/theory/toy_temperature.md`](../results/theory/toy_temperature.md),
figure `toy_temperature.png`):

- **§1–§2 confirmed.** As $\sigma$ grows the shifted Bayes ceiling falls
  ($0.99\to0.63$) and the clean-trained model tracks just under it
  ($0.99\to0.60$) — competence is at the information ceiling. Meanwhile the model's
  mean confidence barely moves ($\approx0.97$), so it is **not** calibrated under
  shift and the confident-error rate (p$\ge$0.9 **and** wrong) rises
  $0.006\to0.38$. Confidence fails to fall with $I(\tilde X;Y)$: exactly the
  Proposition 1 contrapositive.
- **§3 confirmed.** A single global temperature fit on clean validation
  ($T_{\text{global}}=1.64$) cuts clean ECE but leaves ECE under shift essentially
  intact (at $\sigma=3$: $0.37\to0.35$ vs. $0.015$ for the per-regime oracle). The
  per-regime optimal temperature $T^\*_\sigma$ sweeps $1.77\to15.4$ — strongly
  heteroscedastic — and the residual ECE left by the global scalar grows with
  $|T^\*_\sigma-T_{\text{global}}|$ (Pearson $r=0.99$), the measurable face of the
  $\operatorname{Var}_C(\beta^\*)$ lower bound.

A toy cannot prove a universal law; its role is that the mechanism is *exact and
checkable* here, so the inequalities above are not just asserted but instantiated.

---

## 5. The reinforcement-learning parallel: a belief-state information bottleneck

The same structure governs the RL / memory leg (Track B), via beliefs instead of
pixels.

**Setup.** In a POMDP the agent never sees the state $s_t$; the statistic that is
*sufficient* for the optimal policy and value is the **belief**
$b_t=\Pr(s_t\mid h_t)$, a function of the whole history $h_t=(o_{1:t},a_{1:t-1})$.
Optimal value $V^\*$ is attainable only by a policy that is a function of $b_t$.

**A capacity bottleneck gives an optimality-gap lower bound.** A memory architecture
compresses the history into an internal state $z_t=g(h_t)$ of bounded capacity. By
the DPI along $s_t\to h_t\to z_t$,

$$I(z_t;s_t)\ \le\ \min\big(I(h_t;s_t),\ \mathrm{capacity}(z)\big).$$

If the belief sufficient statistic requires more information to represent than the
memory can hold — i.e. $\mathrm{capacity}(z) < I(h_t;s_t)$ at the states where it
matters — then $z_t$ is an *insufficient* statistic, and a rate–distortion / Fano
argument lower-bounds the induced value loss: the optimality gap $V^\*-V^{\pi(z)}$
is bounded below by an increasing function of the information deficit
$I(h_t;s_t)-I(z_t;s_t)$. (This is the structural statement; we do not claim a tight
constant for our specific environment — it is a mechanism, made rigorous in the
bottleneck sense, not a computed bound.)

**Connection to the retention crossover at $H\approx 8$.** Track B's depth analysis
([`results/track_b_horizon/`](../results/track_b_horizon/)) varies the *required
memory horizon* $H$: the number of steps the last informative observation must be
carried across a blackout. A frame-stack of window $W$ can represent a belief that
depends on at most the last $W$ observations; once $H>W$ its $z_t$ **cannot** encode
the needed statistic, so $I(z_t;s_t)$ saturates below $I(h_t;s_t)$ and the
optimality gap must grow — precisely what is observed, with the gap-minimizing
architecture switching from frame-stack to attention right at the window's edge
($H\approx 8$). Attention over a length-$L$ context pushes the wall out to $H\approx
L$; a recurrent state could in principle hold it indefinitely but, under PPO, fails
to *learn* the latch (a learnability gap, not a capacity gap — an honest distinction,
see [`docs/LIMITATIONS.md`](LIMITATIONS.md)).

So the three legs share one skeleton: **performance is bounded by the task-relevant
information that survives into the representation the system acts on** (Fano/DPI),
and **a system that does not re-estimate its confidence (vision/RAG) or cannot
represent the sufficient statistic (RL) pays a lower-bounded price that the cheap
per-domain patch does not remove.**

---

## 6. What is proved, and what is not

| Claim | Status |
|---|---|
| Degradation can only destroy label information ($I(\tilde X;Y)\le I(X;Y)$) | **Proved** (DPI) |
| The achievable-accuracy ceiling is non-increasing in information loss | **Proved** (Fano), direction only |
| A *calibrated* predictor's confidence must fall with information loss; staying confident ⇒ miscalibrated | **Proved** (Prop 1), under top-label calibration |
| A single global temperature leaves residual calibration error $\ge\tfrac12\mathbb E[C]\operatorname{Var}_C(\beta^\*)$, $=0$ iff homoscedastic | **Proved** (Prop 2), under a local-convex calibration-error model |
| Both hold exactly in a solvable Gaussian-mixture channel | **Confirmed empirically** (§4, toy) |
| POMDP optimality gap is lower-bounded by a belief-state information deficit | **Structural / bottleneck argument**, not a tight constant for our env |
| The LSTM's failure is capacity vs. learnability | **Open** (we show PPO-LSTM does not learn the latch; not that no method could) |

The honest-framing rule of the whole project applies here too: the inequalities are
real and the mechanism is sound, but they bound *directions and impossibilities*
(confidence must fall; one scalar cannot suffice), not exact magnitudes for every
real system — those are what the empirical tracks measure, with their own caveats.
