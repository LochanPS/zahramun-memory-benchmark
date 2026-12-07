## Optimality gap — mechanism = noise

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | **1.00** | +0.00 | +0.01 | +0.03 |
| 1 | 0.97 | 0.99 | 0.79 | **1.00** | +0.03 | +0.01 | +0.21 |
| 2 | 0.81 | 0.79 | 0.71 | **0.99** | +0.18 | +0.20 | +0.28 |
| 3 | 0.61 | 0.76 | 0.46 | **0.97** | +0.36 | +0.21 | +0.51 |
| 4 | 0.45 | 0.56 | 0.47 | **0.93** | +0.47 | +0.36 | +0.46 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 10.0 | 12.1 | 17.2 | 7.6 |
| 1 | 16.2 | 12.8 | 36.6 | 9.2 |
| 2 | 38.0 | 36.1 | 45.3 | 15.7 |
| 3 | 55.4 | 43.7 | 65.6 | 22.4 |
| 4 | 66.4 | 59.3 | 66.2 | 28.0 |

![win-rate](figures/beacon_noise_winrate.png)
