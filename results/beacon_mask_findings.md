## Optimality gap — mechanism = mask

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | **1.00** | +0.00 | +0.01 | +0.03 |
| 0.25 | 1.00 | 0.97 | 0.89 | **1.00** | +0.00 | +0.03 | +0.11 |
| 0.5 | 0.79 | 0.95 | 0.84 | **1.00** | +0.21 | +0.05 | +0.16 |
| 0.7 | 0.45 | 0.64 | 0.43 | **1.00** | +0.55 | +0.36 | +0.57 |
| 0.85 | 0.37 | 0.39 | 0.24 | **1.00** | +0.63 | +0.61 | +0.76 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 10.0 | 12.1 | 17.2 | 7.6 |
| 0.25 | 14.4 | 18.0 | 32.2 | 7.8 |
| 0.5 | 40.4 | 24.8 | 39.1 | 8.3 |
| 0.7 | 69.2 | 52.2 | 73.2 | 9.5 |
| 0.85 | 76.5 | 74.3 | 82.7 | 12.4 |

![win-rate](figures/beacon_mask_winrate.png)
