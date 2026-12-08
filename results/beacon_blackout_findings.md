## Optimality gap — mechanism = blackout

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | **1.00** | +0.00 | +0.01 | +0.03 |
| 2 | 0.43 | 0.81 | 0.65 | **1.00** | +0.57 | +0.19 | +0.35 |
| 4 | 0.35 | 0.57 | 0.40 | **1.00** | +0.65 | +0.43 | +0.60 |
| 8 | 0.17 | 0.30 | 0.19 | **1.00** | +0.83 | +0.70 | +0.81 |
| 16 | 0.18 | 0.21 | 0.19 | **1.00** | +0.82 | +0.79 | +0.81 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 10.0 | 12.1 | 17.2 | 7.6 |
| 2 | 70.3 | 35.4 | 49.8 | 7.6 |
| 4 | 75.8 | 55.8 | 72.4 | 7.6 |
| 8 | 87.3 | 77.3 | 86.0 | 7.6 |
| 16 | 87.8 | 85.4 | 86.7 | 7.6 |

![win-rate](figures/beacon_blackout_winrate.png)
