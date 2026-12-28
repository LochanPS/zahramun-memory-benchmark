## Optimality gap — mechanism = decay

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | **1.00** | +0.00 | +0.00 | +0.03 |
| 0.3 | 0.97 | 0.98 | 0.85 | **1.00** | +0.03 | +0.02 | +0.15 |
| 0.6 | 0.96 | 0.97 | 0.77 | **1.00** | +0.04 | +0.03 | +0.23 |
| 1 | 0.74 | 0.85 | 0.62 | **1.00** | +0.26 | +0.15 | +0.38 |
| 1.5 | 0.65 | 0.75 | 0.61 | **1.00** | +0.35 | +0.25 | +0.39 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.6 | 11.4 | 17.2 | 7.6 |
| 0.3 | 18.0 | 14.4 | 31.9 | 7.6 |
| 0.6 | 22.2 | 20.1 | 42.0 | 7.8 |
| 1 | 42.9 | 33.5 | 54.4 | 8.1 |
| 1.5 | 50.6 | 44.7 | 58.7 | 8.4 |

![win-rate](figures/beacon_decay_winrate.png)
