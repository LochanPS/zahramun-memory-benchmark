# Transformer checkpoint — four-agent comparison

Win-rate (mean over seeds: MLP/frame-stack 10 on noise+blackout, LSTM/Transformer 3). MLP/stack4 @150k, LSTM/Transformer @400k. Bayes-optimal ceiling from the matched filter.


## noise

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.96 | 0.93 | **1.00** |
| 1 | 0.98 | 0.99 | 0.87 | 0.72 | **1.00** |
| 2 | 0.89 | 0.90 | 0.80 | 0.67 | **0.99** |
| 3 | 0.81 | 0.87 | 0.54 | 0.56 | **0.97** |
| 4 | 0.71 | 0.75 | 0.47 | 0.49 | **0.93** |

## blackout

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.96 | 0.93 | **1.00** |
| 2 | 0.54 | 0.86 | 0.68 | 0.71 | **1.00** |
| 4 | 0.29 | 0.69 | 0.50 | 0.56 | **1.00** |
| 8 | 0.18 | 0.37 | 0.31 | 0.52 | **1.00** |
| 16 | 0.18 | 0.22 | 0.21 | 0.45 | **1.00** |
