# POPGym external-validity findings

Independent replication of the beacon study's two-axis result on the public POPGym benchmark. Metric: mean episodic return (POPGym-normalised; ~1 solved, ~0 chance, negative worse-than-chance). 3 seeds/cell unless noted. Fast agents (MLP/stack4/xf) 500k steps; LSTM 300k (RecurrentPPO is slow on POPGym — its long-horizon numbers are budget-limited, not capability claims).

## Retention — RepeatPrevious (recall the token k steps back)

- **k=4**: mlp=-0.50±0.01(n3)  stack4=1.00±0.00(n3)  xf=0.94±0.01(n3)  lstm=0.98±0.02(n3)
- **k=32**: mlp=-0.50±0.01(n3)  stack4=-0.50±0.01(n3)  xf=-0.50±0.01(n3)  lstm=-0.48±0.01(n3)
- **k=64**: mlp=-0.51±0.00(n3)  stack4=-0.51±0.00(n3)  xf=-0.49±0.00(n3)  lstm=-0.51±0.01(n3)

**Reading:** recall capacity tracks window length. At k=4 every agent with a window >=4 solves it (stack4, xf, lstm) and the memoryless MLP fails. At k=32 and k=64 *every* bounded-window agent fails, and the LSTM does not learn the latch within budget — matching the beacon-blackout crossover.

## Filtering — Position-Only CartPole (velocity hidden, must be inferred)

- **CartPole (clean)**: mlp=0.22±0.00(n3)  stack4=1.00±0.00(n3)  xf=1.00±0.00(n3)  lstm=1.00±0.00(n3)
- **CartPole (noisy)**: mlp=0.26±0.01(n3)  stack4=0.57±0.01(n3)  xf=0.40±0.02(n3)  lstm=0.52±0.06(n3)

**Reading:** filtering needs *some* memory but only a short one. Clean: MLP fails (can't infer velocity from one frame) while any windowed/recurrent agent solves it perfectly. Noisy: a short window (stack4) does best; crucially the longer-window Transformer does *worse* — extra memory dilutes rather than denoises an i.i.d.-noisy observation. So 'more memory' is not uniformly better; it depends on whether the task is retention- or filtering-bound.

## Why this matters

The same filtering-vs-retention dissociation found in our controlled beacon environment reproduces on an independent, widely-used benchmark with a different task family — evidence the distinction is a property of the problem structure, not an artefact of our environment.

