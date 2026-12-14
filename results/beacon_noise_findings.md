## Optimality gap — mechanism = noise

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.96 | **1.00** | +0.00 | +0.00 | +0.04 |
| 1 | 0.98 | 0.99 | 0.87 | **1.00** | +0.02 | +0.01 | +0.13 |
| 2 | 0.89 | 0.90 | 0.80 | **0.99** | +0.10 | +0.09 | +0.19 |
| 3 | 0.81 | 0.87 | 0.54 | **0.97** | +0.16 | +0.10 | +0.43 |
| 4 | 0.71 | 0.75 | 0.47 | **0.93** | +0.22 | +0.18 | +0.46 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.4 | 10.6 | 17.7 | 7.6 |
| 1 | 15.8 | 13.1 | 30.3 | 9.2 |
| 2 | 29.0 | 26.2 | 38.8 | 15.7 |
| 3 | 40.8 | 33.0 | 61.7 | 22.4 |
| 4 | 51.3 | 46.4 | 66.5 | 28.0 |

![win-rate](figures/beacon_noise_winrate.png)
