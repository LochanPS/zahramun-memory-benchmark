# RL confidence leg — policy commitment vs competence (3 seeds)

> **Finding.** A clean-trained frame-stack PPO agent on the beacon POMDP: as observation noise rises, its **win-rate falls while its policy commitment (1 − normalized action entropy) rises** — it acts *more* decisively as it degrades, instead of hedging. This is the RL face of the cross-modal law: expressed confidence does not track competence down.

Architecture frame_stack_ppo, mechanism noise, 3 seeds × 80 episodes.

| noise | sev | win-rate | policy commitment | (ref) win/ceiling | (ref) commit-on-loss |
|---|---|---|---|---|---|
| 0 | 0.00 | 0.925 ± 0.090 | 0.600 ± 0.086 | 0.92 | 0.34 |
| 1 | 0.12 | 0.912 ± 0.152 | 0.632 ± 0.093 | 0.91 | 0.17 |
| 2 | 0.25 | 0.900 ± 0.173 | 0.657 ± 0.110 | 0.91 | 0.17 |
| 3 | 0.38 | 0.888 ± 0.195 | 0.677 ± 0.119 | 0.90 | 0.18 |
| 4 | 0.50 | 0.854 ± 0.231 | 0.687 ± 0.118 | 0.91 | 0.46 |
| 6 | 0.75 | 0.750 ± 0.286 | 0.701 ± 0.115 | 1.02 | 0.46 |
| 8 | 1.00 | 0.700 ± 0.274 | 0.709 ± 0.111 | 1.08 | 0.71 |

## Honest caveats

- **Single architecture + mechanism** (frame-stack PPO, additive noise). A scoped decoupling demonstration, not a full re-sweep across architectures/axes.

- **Competence = raw win-rate.** We do not divide by the analytic Bayes ceiling: the trained agent *exceeds* that ceiling's win-rate at high noise (win/ceiling > 1), so it is not a valid upper bound for this win criterion. The 'win/ceiling' column is shown only for reference.

- **Confidence = commitment over all steps**, not commitment-on-loss: a strong agent that rarely loses has no lost-episode steps, where the per-loss metric degenerates to 0. commit_all is defined everywhere and is the robust signal.

- **Mechanism of the rise.** Under heavy noise the agent appears to fall back to a low-entropy default policy (ignoring the uninformative observation) — committing to a fixed action while uninformed, which is exactly confident blindness, but it means competence does not collapse to chance the way the vision models do.
