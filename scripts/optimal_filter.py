"""
Bayes-optimal reference estimators for BeaconTrackingEnv (the contribution).

The beacon is a *static* 2-D target; the agent sees a degraded estimate of its
position each step under a known generative model (see beacon_env.py). Because
the model is known, there is an optimal estimator of the true position:

  - noise / decay / mask  -> a Kalman filter for a static state with (possibly
    time-varying) Gaussian measurement noise. For a static state this reduces to
    the inverse-variance-weighted mean of the observations; an exact reading
    (quality 1, i.e. mask-unmasked or clean) pins the estimate immediately. The
    per-step measurement std is recoverable from the observed ``quality``
    (quality = 1 / (1 + std)).
  - drift : the reading follows a biased random walk reset to the truth on a
    stochastic refresh, which is non-Gaussian in the useful latent, so we use a
    particle filter over (true position, current drift).

An ``OptimalFilterAgent`` acts greedily toward the filtered estimate; its
win-rate / steps-to-target define the **performance ceiling**, and each learned
architecture's **optimality gap** is ceiling - architecture, per mechanism.

Run a quick ceiling report:
    python scripts/optimal_filter.py --mechanisms noise mask decay drift \
        --intensities 1 2 3 --episodes 100
"""

from __future__ import annotations
import argparse
import numpy as np

from zahramun.env.beacon_env import (
    BeaconTrackingEnv, MECHANISMS, DEFAULT_INTENSITY, _REFRESH_PROB, N_ACTIONS,
)


# ─── Filters ──────────────────────────────────────────────────────────────────

class KalmanBeaconFilter:
    """Inverse-variance-weighted estimate of a static position (optimal for the
    linear-Gaussian mechanisms: clean, noise, decay, and mask)."""

    def __init__(self, grid_size: int):
        c = (grid_size - 1) / 2.0
        self.prior = np.array([c, c], dtype=np.float64)
        self.reset()

    def reset(self):
        self._ws = np.zeros(2, dtype=np.float64)   # sum est / R
        self._prec = 0.0                            # sum 1 / R
        self._exact = None                          # a ground-truth reading, if seen

    def update(self, est: np.ndarray, quality: float):
        if quality <= 1e-9:
            return                                  # masked / no usable reading
        std = 1.0 / quality - 1.0
        if std <= 1e-6:                             # exact reading -> pins the truth
            self._exact = np.asarray(est, dtype=np.float64).copy()
            return
        R = std * std
        self._ws += np.asarray(est, dtype=np.float64) / R
        self._prec += 1.0 / R

    def estimate(self) -> np.ndarray:
        if self._exact is not None:
            return self._exact
        if self._prec > 0:
            return self._ws / self._prec
        return self.prior


class ParticleBeaconFilter:
    """Particle filter over (true position, drift) for the drift mechanism,
    mirroring the env's biased-random-walk-with-refresh generative model."""

    def __init__(self, grid_size: int, intensity: float, n_particles: int = 600,
                 obs_eps: float = 0.5, seed: int = 0):
        self.g = grid_size
        self.sigma = intensity
        self.n = n_particles
        self.eps2 = obs_eps * obs_eps
        self.rng = np.random.default_rng(seed)
        self.centre = np.array([(grid_size - 1) / 2.0] * 2, dtype=np.float64)
        self.reset()

    def reset(self):
        self.theta = self.rng.uniform(0, self.g - 1, size=(self.n, 2))
        self.drift = np.zeros((self.n, 2), dtype=np.float64)
        self.w = np.full(self.n, 1.0 / self.n)

    def update(self, est: np.ndarray, quality: float):
        est = np.asarray(est, dtype=np.float64)
        # Predict the drift forward exactly as the env does.
        refresh = self.rng.random(self.n) < _REFRESH_PROB
        self.drift[refresh] = 0.0
        dirs = np.sign(self.centre - self.theta)
        dirs[dirs == 0] = 1.0
        step = dirs * self.rng.normal(self.sigma, self.sigma, size=(self.n, 2))
        self.drift[~refresh] += step[~refresh]
        # Weight by the (near-deterministic) observation model obs = theta + drift.
        pred = self.theta + self.drift
        sq = np.sum((est - pred) ** 2, axis=1)
        logw = -0.5 * sq / self.eps2
        logw -= logw.max()
        w = self.w * np.exp(logw)
        s = w.sum()
        if s <= 0 or not np.isfinite(s):
            self.w = np.full(self.n, 1.0 / self.n)
        else:
            self.w = w / s
            self._maybe_resample()

    def _maybe_resample(self):
        ess = 1.0 / np.sum(self.w ** 2)
        if ess < self.n / 2:
            idx = self.rng.choice(self.n, size=self.n, p=self.w)
            self.theta = self.theta[idx]
            self.drift = self.drift[idx]
            self.w = np.full(self.n, 1.0 / self.n)

    def estimate(self) -> np.ndarray:
        return np.sum(self.w[:, None] * self.theta, axis=0)


def make_filter(mechanism: str, grid_size: int, intensity: float, seed: int = 0):
    if mechanism == "drift":
        return ParticleBeaconFilter(grid_size, intensity, seed=seed)
    return KalmanBeaconFilter(grid_size)


# ─── Optimal-filter agent (performance ceiling) ──────────────────────────────

class OptimalFilterAgent:
    """Greedy go-to controller on top of the Bayes-optimal position estimate.
    Acts only on what the policy sees (agent pos, degraded estimate, quality)."""

    def __init__(self, mechanism: str, grid_size: int, intensity: float, seed: int = 0):
        self.g = grid_size
        self.filt = make_filter(mechanism, grid_size, intensity, seed=seed)

    def reset(self):
        self.filt.reset()

    def act(self, obs: np.ndarray) -> int:
        denom = max(self.g - 1, 1)
        ax, ay = obs[0] * denom, obs[1] * denom
        est = np.array([obs[2] * denom, obs[3] * denom], dtype=np.float64)
        quality = float(obs[4])
        self.filt.update(est, quality)
        tx, ty = np.clip(np.round(self.filt.estimate()), 0, self.g - 1)
        if tx > ax:
            return 2
        if tx < ax:
            return 3
        if ty > ay:
            return 1
        if ty < ay:
            return 0
        return 4


# ─── Ceiling evaluation ──────────────────────────────────────────────────────

def eval_ceiling(mechanism: str, intensity: float, episodes: int,
                 grid_size: int = 11, max_steps: int = 100, seed_start: int = 5000):
    wins, steps, loc_errs, raw_errs = 0, [], [], []
    for i in range(episodes):
        s = seed_start + i
        env = BeaconTrackingEnv(grid_size=grid_size, max_steps=max_steps,
                                mechanism=mechanism, intensity=intensity, seed=s)
        agent = OptimalFilterAgent(mechanism, grid_size, intensity, seed=s)
        agent.reset()
        obs, _ = env.reset(seed=s)
        denom = max(grid_size - 1, 1)
        ep_loc, ep_raw, t = [], [], 0
        while True:
            a = agent.act(obs)
            true = np.array(env.beacon, dtype=np.float64)          # for metrics only
            ep_loc.append(float(np.linalg.norm(agent.filt.estimate() - true)))
            ep_raw.append(float(np.linalg.norm(
                np.array([obs[2] * denom, obs[3] * denom]) - true)))
            obs, _, term, trunc, info = env.step(a)
            t += 1
            if term:
                wins += 1
                steps.append(t)
                break
            if trunc:
                break
        loc_errs.append(np.mean(ep_loc))
        raw_errs.append(np.mean(ep_raw))
    n = episodes
    return {
        "mechanism": mechanism, "intensity": intensity,
        "win": wins / n,
        "mean_steps": float(np.mean(steps)) if steps else float("nan"),
        "filter_loc_err": float(np.mean(loc_errs)),
        "raw_loc_err": float(np.mean(raw_errs)),
    }


def main():
    p = argparse.ArgumentParser(description="Optimal-filter ceiling for BeaconTrackingEnv")
    p.add_argument("--mechanisms", nargs="+", default=["noise", "mask", "decay", "drift"],
                   choices=list(MECHANISMS))
    p.add_argument("--intensities", nargs="+", type=float, default=None,
                   help="Intensities to test; default = each mechanism's DEFAULT_INTENSITY")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--grid", type=int, default=11)
    p.add_argument("--max-steps", type=int, default=100)
    args = p.parse_args()

    print(f"{'mechanism':<9} {'inten':>6} {'ceil_win':>9} {'steps':>7} "
          f"{'filt_err':>9} {'raw_err':>8}  (filter vs single-reading localisation error)")
    for mech in args.mechanisms:
        intens = args.intensities or [DEFAULT_INTENSITY[mech]]
        for inten in intens:
            r = eval_ceiling(mech, inten, args.episodes, args.grid, args.max_steps)
            print(f"{r['mechanism']:<9} {r['intensity']:>6.2f} {r['win']:>9.3f} "
                  f"{r['mean_steps']:>7.1f} {r['filter_loc_err']:>9.3f} "
                  f"{r['raw_loc_err']:>8.3f}")


if __name__ == "__main__":
    main()
