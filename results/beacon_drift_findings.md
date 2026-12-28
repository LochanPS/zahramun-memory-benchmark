## Optimality gap — mechanism = drift

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | **0.98** | -0.02 | -0.01 | +0.02 |
| 0.3 | 0.98 | 0.95 | 0.77 | **0.95** | -0.03 | -0.00 | +0.18 |
| 0.6 | 0.68 | 0.67 | 0.52 | **0.88** | +0.20 | +0.21 | +0.36 |
| 1 | 0.41 | 0.55 | 0.31 | **0.68** | +0.27 | +0.12 | +0.36 |
| 1.5 | 0.37 | 0.42 | 0.21 | **0.47** | +0.10 | +0.06 | +0.27 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.6 | 11.4 | 17.2 | 7.5 |
| 0.3 | 17.8 | 21.4 | 41.0 | 7.9 |
| 0.6 | 48.3 | 49.7 | 63.0 | 8.4 |
| 1 | 71.3 | 60.5 | 77.8 | 8.9 |
| 1.5 | 73.9 | 71.7 | 84.5 | 8.6 |

![win-rate](figures/beacon_drift_winrate.png)
