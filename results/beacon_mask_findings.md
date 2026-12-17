## Optimality gap — mechanism = mask

Win-rate (mean over seeds) and mean steps-to-target per agent, the Bayes-optimal ceiling, and each agent's gap below it.

| intensity | MLP win | stack4 win | LSTM win | **optimal** | gap MLP | gap stack4 | gap LSTM |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.96 | **1.00** | +0.00 | +0.00 | +0.04 |
| 0.25 | 1.00 | 0.97 | 0.91 | **1.00** | +0.00 | +0.03 | +0.09 |
| 0.5 | 0.84 | 0.91 | 0.82 | **1.00** | +0.16 | +0.09 | +0.18 |
| 0.7 | 0.53 | 0.66 | 0.44 | **1.00** | +0.47 | +0.34 | +0.56 |
| 0.85 | 0.34 | 0.46 | 0.29 | **1.00** | +0.66 | +0.54 | +0.71 |

### Mean steps-to-target (lower = more efficient)

| intensity | MLP | stack4 | LSTM | optimal |
|---|---|---|---|---|
| 0 | 9.6 | 11.4 | 17.7 | 7.6 |
| 0.25 | 15.6 | 18.4 | 28.6 | 7.8 |
| 0.5 | 38.5 | 28.3 | 40.9 | 8.3 |
| 0.7 | 65.5 | 50.5 | 72.2 | 9.5 |
| 0.85 | 77.2 | 70.3 | 81.4 | 12.4 |

![win-rate](figures/beacon_mask_winrate.png)
