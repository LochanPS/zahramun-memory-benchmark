## Optimality gap — mechanism = noise

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | **1.00** | +0.00 | +0.00 | +0.00 |
| 1 | 1.00 | 1.00 | 0.88 | **1.00** | +0.00 | +0.00 | +0.12 |
| 2 | 0.93 | 1.00 | 0.92 | **0.99** | +0.06 | -0.01 | +0.07 |
| 3 | 0.77 | 0.89 | 0.72 | **0.97** | +0.20 | +0.08 | +0.25 |
| 4 | 0.70 | 0.73 | 0.65 | **0.93** | +0.23 | +0.20 | +0.28 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.8 | 9.8 | 12.5 | 7.6 |
| 1 | 12.7 | 11.5 | 25.3 | 9.2 |
| 2 | 28.3 | 18.9 | 24.6 | 15.7 |
| 3 | 46.2 | 33.9 | 45.2 | 22.4 |
| 4 | 55.6 | 51.2 | 54.3 | 28.0 |

![win-rate](figures/beacon_noise_winrate.png)
