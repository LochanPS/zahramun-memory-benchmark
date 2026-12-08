"""
BeaconTrackingEnv — minimal POMDP probe for the memory-degradation study.

This is the confound-free counterpart to ZahramunEnv. No combat, no map
generation, no survival — success depends ONLY on integrating a *degraded
estimate of a static target's position* over time. That isolation is what makes
the memory question clean and gives every degradation mechanism an *analytic*
optimal estimator (Kalman filter for the linear-Gaussian cases, particle filter
for masking/drift), so each architecture can be scored by its **optimality gap**.

World
-----
- A ``grid_size`` x ``grid_size`` grid. The agent is at an integer cell and
  **knows its own position exactly**. A static "beacon" sits at a random cell.
- Each step the agent observes a *degraded estimate* of the beacon position,
  produced fresh by the selected degradation ``mechanism`` at the given
  ``intensity``. The agent never observes the true beacon position in its input;
  reward shaping uses the truth but shaping is a training signal only (it never
  enters the observation — potential-based, policy-invariant, Ng et al. 1999).

Observation (float32, low-dim)
------------------------------
``[ax, ay, ex, ey, quality, last_action]`` where ``ax, ay`` are the agent's
exact position (normalised to [0, 1]); ``ex, ey`` the degraded beacon estimate
(normalised, clipped to a padded range; grid-centre sentinel when masked);
``quality`` in [0, 1] is the current signal quality (1 = fresh/valid, lower when
stale or masked); ``last_action`` the previous action normalised.

Degradation mechanisms (each isolatable, fresh each step)
---------------------------------------------------------
- ``clean`` : estimate = truth. Memory irrelevant (control / upper bound).
- ``noise`` : estimate = truth + N(0, intensity) i.i.d. each step.
              Temporally integrable -> a memory agent can average successive
              readings toward the truth; a memoryless one cannot. Optimal
              estimator for a static target = the running mean (a Kalman filter
              with zero process noise).
- ``mask``  : with prob = intensity the reading is MASKED (quality 0, estimate
              reported as grid centre); otherwise the true position. Optimal =
              hold the last unmasked reading (trivial for memory, impossible
              for a memoryless policy).
- ``decay`` : estimate = truth + N(0, intensity * age) where ``age`` is the
              steps since the last stochastic "refresh" (refresh prob 0.25
              resets age to 0). Recent readings precise, stale ones noisy ->
              a memory agent prefers the freshest reading.
- ``drift`` : a latent reported estimate does a biased random walk away from the
              truth, reset to the truth on each stochastic refresh (prob 0.25).
              A memory agent can model the walk and correct it.
- ``blackout`` : RETENTION-HORIZON axis. The true reading is shown for one step,
              then withheld (quality 0, grid-centre sentinel) for a CONTIGUOUS
              block of ``intensity`` steps, repeating. Unlike ``mask`` (whose
              gaps are i.i.d. and heal in ~1 step), the gap length is the knob,
              so ``intensity`` = how many steps a fact must be held with no
              signal. Optimal = remember the last true reading (a static target
              never moves). A memoryless policy is blind during every gap; a
              fixed k-frame window is blind once the gap exceeds k; only
              unbounded recurrence bridges an arbitrary horizon. This isolates
              *retention length* as the independent variable — the one axis the
              other four mechanisms (which re-supply a reading every step) never
              vary.

``intensity`` is interpreted in each mechanism's natural unit (tiles of std for
noise/decay, mask probability for mask, per-step drift std for drift, contiguous
blackout length in steps for blackout). The ``--levels`` axis of the sweep
harness maps directly onto ``intensity``.

Action
------
``Discrete(5)``: 0 up, 1 down, 2 right, 3 left, 4 wait. Moves clamp at the walls.

Reward
------
Potential-based shaping toward the TRUE beacon (``+shaping_scale`` per tile of
Manhattan progress), a small per-step penalty, and ``+1`` with termination on
reaching the beacon. Episodes truncate at ``max_steps``.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional

MECHANISMS = ("clean", "noise", "mask", "decay", "drift", "blackout")

# Natural-unit default intensities per mechanism (used by sanity / smoke tests).
DEFAULT_INTENSITY = {
    "clean": 0.0,
    "noise": 2.0,   # tiles of Gaussian std, i.i.d. each step
    "mask": 0.5,    # probability a reading is masked
    "decay": 0.6,   # tiles of std per step of staleness
    "drift": 0.8,   # tiles of std per step of the biased walk
    "blackout": 8,  # contiguous steps the true reading is withheld (retention horizon)
}

_REFRESH_PROB = 0.25     # decay / drift: prob of a fresh true reading each step
_ACTION_DELTA = {
    0: (0, -1),   # up
    1: (0,  1),   # down
    2: (1,  0),   # right
    3: (-1, 0),   # left
    4: (0,  0),   # wait
}
N_ACTIONS = len(_ACTION_DELTA)


class BeaconTrackingEnv(gym.Env):
    """Minimal static-target localisation POMDP with dial-able degradation."""

    metadata = {"render_modes": ["ansi"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = 11,
        max_steps: int = 100,
        mechanism: str = "noise",
        intensity: Optional[float] = None,
        min_separation: int = 2,
        shaping_scale: float = 0.1,
        step_penalty: float = 0.01,
        seed: Optional[int] = None,
    ):
        super().__init__()
        if mechanism not in MECHANISMS:
            raise ValueError(f"mechanism must be one of {MECHANISMS}, got {mechanism!r}")
        self.grid_size = int(grid_size)
        self.max_steps = int(max_steps)
        self.mechanism = mechanism
        self.intensity = (DEFAULT_INTENSITY[mechanism] if intensity is None
                          else float(intensity))
        self.min_separation = int(min_separation)
        self.shaping_scale = float(shaping_scale)
        self.step_penalty = float(step_penalty)
        self._seed = seed

        # obs: [ax, ay, ex, ey, quality, last_action]; estimates can overshoot the
        # grid under noise, so the normalised range is padded to [-1, 2].
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._rng: Optional[np.random.Generator] = None
        self.agent = (0, 0)
        self.beacon = (0, 0)
        self.t = 0
        self._last_action = N_ACTIONS - 1          # start as "wait"
        self._age = 0                               # decay: steps since refresh
        self._drift = np.zeros(2, dtype=np.float64)  # drift: current reported offset
        self._loc_err_sum = 0.0                     # mean localisation error metric

    # ─── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ep_seed = seed if seed is not None else self._seed
        self._rng = np.random.default_rng(ep_seed)

        g = self.grid_size
        self.agent = (int(self._rng.integers(g)), int(self._rng.integers(g)))
        while True:
            self.beacon = (int(self._rng.integers(g)), int(self._rng.integers(g)))
            if self._manhattan(self.agent, self.beacon) >= self.min_separation:
                break

        self.t = 0
        self._last_action = N_ACTIONS - 1
        self._age = 0
        self._drift = np.zeros(2, dtype=np.float64)
        self._loc_err_sum = 0.0
        return self._build_obs(), self._info(done=False)

    def step(self, action: int):
        action = int(action)
        prev_dist = self._manhattan(self.agent, self.beacon)

        dx, dy = _ACTION_DELTA[action]
        g = self.grid_size
        self.agent = (int(np.clip(self.agent[0] + dx, 0, g - 1)),
                      int(np.clip(self.agent[1] + dy, 0, g - 1)))
        self._last_action = action
        self.t += 1

        cur_dist = self._manhattan(self.agent, self.beacon)
        reward = self.shaping_scale * (prev_dist - cur_dist) - self.step_penalty

        terminated = False
        if self.agent == self.beacon:
            reward += 1.0
            terminated = True
        truncated = self.t >= self.max_steps

        obs = self._build_obs()
        return obs, float(reward), terminated, truncated, self._info(done=terminated or truncated)

    # ─── Degradation + observation ───────────────────────────────────────────────

    def _degraded_estimate(self) -> tuple[np.ndarray, float]:
        """Return (estimate_xy, quality) for the beacon, fresh for this step."""
        true = np.array(self.beacon, dtype=np.float64)
        g = self.grid_size
        centre = np.array([(g - 1) / 2.0, (g - 1) / 2.0])

        if self.mechanism == "clean":
            return true, 1.0

        if self.mechanism == "noise":
            est = true + self._rng.normal(0.0, self.intensity, size=2)
            quality = 1.0 / (1.0 + self.intensity)
            return est, quality

        if self.mechanism == "mask":
            if self._rng.random() < self.intensity:
                return centre, 0.0                 # masked: no usable reading this step
            return true.copy(), 1.0

        if self.mechanism == "blackout":
            # Retention horizon: reveal truth for 1 step, then withhold it for a
            # CONTIGUOUS block of `intensity` steps, repeating. The gap length is
            # the independent variable; the target is static, so the optimal act
            # is simply to remember the last true reading across the gap.
            gap = int(round(self.intensity))
            if gap <= 0:
                return true.copy(), 1.0            # intensity 0 == clean
            if self.t % (gap + 1) == 0:
                return true.copy(), 1.0            # periodic reveal
            return centre, 0.0                     # inside the blackout window

        if self.mechanism == "decay":
            if self._rng.random() < _REFRESH_PROB:
                self._age = 0
            else:
                self._age += 1
            std = self.intensity * self._age
            est = true + (self._rng.normal(0.0, std, size=2) if std > 0 else 0.0)
            quality = 1.0 / (1.0 + std)
            return est, quality

        # drift: biased random walk of the reported offset, reset to truth on refresh
        if self._rng.random() < _REFRESH_PROB:
            self._drift = np.zeros(2, dtype=np.float64)
        else:
            direction = np.sign(centre - true)        # bias toward grid centre
            direction[direction == 0] = 1.0
            self._drift = self._drift + direction * self._rng.normal(
                self.intensity, self.intensity, size=2)
        est = true + self._drift
        quality = 1.0 / (1.0 + float(np.linalg.norm(self._drift)))
        return est, quality

    def _build_obs(self) -> np.ndarray:
        est, quality = self._degraded_estimate()
        self._loc_err_sum += float(np.linalg.norm(est - np.array(self.beacon)))
        denom = max(self.grid_size - 1, 1)
        obs = np.array([
            self.agent[0] / denom,
            self.agent[1] / denom,
            float(np.clip(est[0] / denom, -1.0, 2.0)),
            float(np.clip(est[1] / denom, -1.0, 2.0)),
            float(np.clip(quality, 0.0, 1.0)),
            self._last_action / (N_ACTIONS - 1),
        ], dtype=np.float32)
        return obs

    # ─── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _manhattan(a, b) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _info(self, done: bool) -> dict:
        info = {
            "step": self.t,
            "mechanism": self.mechanism,
            "intensity": self.intensity,
            "distance": self._manhattan(self.agent, self.beacon),
            "mean_loc_error": self._loc_err_sum / max(self.t + 1, 1),
        }
        if done:
            # harness reads is_victory for the `win` column
            info["is_victory"] = self.agent == self.beacon
        return info

    def render(self):
        if self.render_mode != "ansi":
            return None
        g = self.grid_size
        rows = []
        for y in range(g):
            row = []
            for x in range(g):
                if (x, y) == self.agent:
                    row.append("@")
                elif (x, y) == self.beacon:
                    row.append("B")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)

    # ─── Scripted oracle (for sanity tests) ─────────────────────────────────────

    def oracle_action(self) -> int:
        """Greedy move that reduces true Manhattan distance (sanity check only)."""
        ax, ay = self.agent
        bx, by = self.beacon
        if bx > ax:
            return 2
        if bx < ax:
            return 3
        if by > ay:
            return 1
        if by < ay:
            return 0
        return 4
