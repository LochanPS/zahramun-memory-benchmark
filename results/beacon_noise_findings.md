## Optimality gap — mechanism = noise

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | **1.00** | +0.00 | +0.00 | +0.03 |
| 1 | 0.98 | 0.99 | 0.79 | **1.00** | +0.02 | +0.01 | +0.21 |
| 2 | 0.89 | 0.90 | 0.71 | **0.99** | +0.10 | +0.09 | +0.28 |
| 3 | 0.81 | 0.87 | 0.46 | **0.97** | +0.16 | +0.10 | +0.51 |
| 4 | 0.71 | 0.75 | 0.47 | **0.93** | +0.22 | +0.18 | +0.46 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.4 | 10.6 | 17.2 | 7.6 |
| 1 | 15.8 | 13.1 | 36.6 | 9.2 |
| 2 | 29.0 | 26.2 | 45.3 | 15.7 |
| 3 | 40.8 | 33.0 | 65.6 | 22.4 |
| 4 | 51.3 | 46.4 | 66.2 | 28.0 |

![win-rate](figures/beacon_noise_winrate.png)
