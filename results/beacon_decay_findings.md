## Optimality gap — mechanism = decay

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | **1.00** | +0.00 | +0.01 | +0.03 |
| 0.3 | 0.95 | 0.97 | 0.85 | **1.00** | +0.05 | +0.03 | +0.15 |
| 0.6 | 0.95 | 0.96 | 0.77 | **1.00** | +0.05 | +0.04 | +0.23 |
| 1 | 0.72 | 0.82 | 0.62 | **1.00** | +0.28 | +0.18 | +0.38 |
| 1.5 | 0.60 | 0.67 | 0.61 | **1.00** | +0.40 | +0.33 | +0.39 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 10.0 | 12.1 | 17.2 | 7.6 |
| 0.3 | 19.9 | 15.8 | 31.9 | 7.6 |
| 0.6 | 22.3 | 21.8 | 42.0 | 7.8 |
| 1 | 44.2 | 37.2 | 54.4 | 8.1 |
| 1.5 | 55.3 | 51.4 | 58.7 | 8.4 |

![win-rate](figures/beacon_decay_winrate.png)
