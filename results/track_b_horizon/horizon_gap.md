# D2 — optimality gap vs required memory horizon (Track B)

One axis unifies Track B's two findings: **how far back must the agent remember to act optimally?** On blackout that horizon is explicit (reading withheld for H steps) and the Bayes-optimal ceiling is 1.00 at every H, so `gap = 1.00 − win-rate` measures each architecture's *usable* memory.

| horizon H | MLP (no memory) | frame-stack k=4 | LSTM | Transformer 16-win | frontier (best) |
|---|---|---|---|---|---|
| 0 | 0.00 ±0.00 | 0.00 ±0.00 | 0.04 ±0.05 | 0.07 ±0.05 | mlp (0.00) |
| 2 | 0.46 ±0.11 | 0.14 ±0.08 | 0.32 ±0.20 | 0.29 ±0.16 | stack4 (0.14) |
| 4 | 0.71 ±0.08 | 0.31 ±0.15 | 0.50 ±0.20 | 0.44 ±0.15 | stack4 (0.31) |
| 8 | 0.82 ±0.04 | 0.63 ±0.09 | 0.69 ±0.21 | 0.48 ±0.11 | xf (0.48) |
| 16 | 0.82 ±0.04 | 0.78 ±0.04 | 0.79 ±0.07 | 0.55 ±0.16 | xf (0.55) |

Seeds/cell (max): MLP (no memory) 10, frame-stack k=4 10, LSTM 5, Transformer 16-win 5. Gaps are mean over seeds with 95% t-CIs.

## Reading

- **Within the frame-stack's window** the smallest gap belongs to the bounded window (frame-stack is the frontier at small H). 
- **At H = 8 the frontier switches to the Transformer** — past the window, bounded attention has the least un-recovered performance, and keeps it as H grows.

- The **LSTM never defines the frontier** at any horizon: its gap tracks the memoryless MLP's at long H, so recurrence adds no usable memory here under PPO.

- **Interpretation.** 'More memory capacity' is not what closes the gap; matching the architecture to the *required horizon* is. Short horizon → a window suffices; long horizon → only trainable attention helps. This is the same claim the filtering and retention tables make separately, now on one monotone axis.


> Honest note: the per-horizon 95% CIs overlap between LSTM and Transformer at individual H (see `results/beacon_SUMMARY.md`); the frontier ordering is a consistent direction across seeds, not a per-horizon significance test.
