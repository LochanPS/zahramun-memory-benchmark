## Optimality gap — mechanism = blackout

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | **1.00** | +0.00 | +0.00 | +0.03 |
| 2 | 0.54 | 0.86 | 0.65 | **1.00** | +0.46 | +0.14 | +0.35 |
| 4 | 0.29 | 0.69 | 0.40 | **1.00** | +0.71 | +0.31 | +0.60 |
| 8 | 0.18 | 0.37 | 0.19 | **1.00** | +0.82 | +0.63 | +0.81 |
| 16 | 0.18 | 0.22 | 0.19 | **1.00** | +0.82 | +0.78 | +0.81 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.4 | 10.6 | 17.2 | 7.6 |
| 2 | 64.8 | 27.9 | 49.8 | 7.6 |
| 4 | 80.8 | 45.9 | 72.4 | 7.6 |
| 8 | 87.2 | 74.6 | 86.0 | 7.6 |
| 16 | 87.4 | 85.1 | 86.7 | 7.6 |

![win-rate](figures/beacon_blackout_winrate.png)
