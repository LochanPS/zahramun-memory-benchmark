# Transformer checkpoint — four-agent comparison

Win-rate (mean over seeds: MLP/frame-stack 10 on noise+blackout, LSTM/Transformer 3). MLP/stack4 @150k, LSTM/Transformer @400k. Bayes-optimal ceiling from the matched filter.


## noise

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | 0.94 | **1.00** |
| 1 | 0.98 | 0.99 | 0.79 | 0.73 | **1.00** |
| 2 | 0.89 | 0.90 | 0.71 | 0.61 | **0.99** |
| 3 | 0.81 | 0.87 | 0.46 | 0.58 | **0.97** |
| 4 | 0.71 | 0.75 | 0.47 | 0.49 | **0.93** |

## blackout

| level | MLP (no memory) | Frame-stack k=4 | LSTM (recurrent) | Transformer (16-window) | **optimal** |
|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.97 | 0.94 | **1.00** |
| 2 | 0.54 | 0.86 | 0.65 | 0.71 | **1.00** |
| 4 | 0.29 | 0.69 | 0.40 | 0.55 | **1.00** |
| 8 | 0.18 | 0.37 | 0.19 | 0.50 | **1.00** |
| 16 | 0.18 | 0.22 | 0.19 | 0.41 | **1.00** |
