# Transformer checkpoint — four-agent comparison

Win-rate (mean over 3 seeds). MLP/stack4 @150k, LSTM/Transformer @400k. Bayes-optimal ceiling from the matched filter.


## noise

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | 0.94 | **1.00** |
| 1 | 0.97 | 0.99 | 0.79 | 0.73 | **1.00** |
| 2 | 0.81 | 0.79 | 0.71 | 0.61 | **0.99** |
| 3 | 0.61 | 0.76 | 0.46 | 0.58 | **0.97** |
| 4 | 0.45 | 0.56 | 0.47 | 0.49 | **0.93** |

## blackout

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.97 | 0.94 | **1.00** |
| 2 | 0.43 | 0.81 | 0.65 | 0.71 | **1.00** |
| 4 | 0.35 | 0.57 | 0.40 | 0.55 | **1.00** |
| 8 | 0.17 | 0.30 | 0.19 | 0.50 | **1.00** |
| 16 | 0.18 | 0.21 | 0.19 | 0.41 | **1.00** |
