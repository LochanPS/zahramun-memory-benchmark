## Optimality gap — mechanism = drift

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | **0.98** | -0.02 | -0.01 | +0.02 |
| 0.3 | 0.96 | 0.96 | 0.77 | **0.95** | -0.01 | -0.01 | +0.18 |
| 0.6 | 0.69 | 0.66 | 0.52 | **0.88** | +0.19 | +0.22 | +0.36 |
| 1 | 0.40 | 0.55 | 0.31 | **0.68** | +0.28 | +0.12 | +0.36 |
| 1.5 | 0.42 | 0.46 | 0.21 | **0.47** | +0.05 | +0.01 | +0.27 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 10.0 | 12.1 | 17.2 | 7.5 |
| 0.3 | 19.7 | 19.8 | 41.0 | 7.9 |
| 0.6 | 46.0 | 50.6 | 63.0 | 8.4 |
| 1 | 72.3 | 60.7 | 77.8 | 8.9 |
| 1.5 | 70.3 | 68.9 | 84.5 | 8.6 |

![win-rate](figures/beacon_drift_winrate.png)
