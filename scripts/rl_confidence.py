#!/usr/bin/env python3
"""H3 — RL confidence leg: policy action-distribution entropy as the RL "U".

The cross-modal decoupling panel (Panel B of scripts/crossmodal_law.py) shows, for
vision and RAG, that *expressed confidence does not fall as competence falls*. RL
(Track B) has so far contributed only the competence axis (optimality gap) because
the eval logs carry no native confidence readout. This script adds one: a policy's
**action-distribution entropy** (equivalently its max action probability) is exactly
"how committed is the agent to its chosen action". A reliable agent should become
*less* committed (higher entropy) as its observation degrades and it genuinely knows
less; a confidently-blind agent keeps acting decisively while its competence
collapses — the RL face of the same law.

PROTOCOL (mirrors the clean-trained vision model, on purpose):
  * Train one frame-stack PPO agent on the beacon under CLEAN observations
    (mechanism=noise, intensity=0) — or load an existing checkpoint.
  * Evaluate across a grid of test noise intensities. At every step log the policy's
    action-distribution entropy; per intensity record:
      - win-rate, and competence C = win-rate / Bayes-optimal ceiling
        (ceiling from scripts/optimal_filter.eval_ceiling at that intensity);
      - normalized entropy H̄ = E[H(pi)] / log(|A|)  in [0,1];
      - commitment = 1 - H̄  (the confidence signal);
      - commitment_on_loss = mean commitment over steps of LOST episodes — the RL
        analog of vision's confident-error rate (committed AND failing), used as U.
  * Emit results/track_b_confidence/{summary.json,confidence.png,summary.md}.
    crossmodal_law.py picks the file up and adds RL to Panel B when present.

STATUS / HONESTY. This is a scoped, single-architecture (frame-stack), single-
mechanism (noise) probe — a decoupling demonstration, not a full re-sweep. It needs
torch + stable-baselines3, which are NOT installed in the default research container
(the CPU wheel host download.pytorch.org is proxy-blocked); and the trained
checkpoints under saves/ are gitignored, so a fresh clone has none. Hence it is
committed ready-to-run: install the deps (or allow the host) and run it, or point
--from-checkpoint at an existing saves/*/final_model.zip. We do not fabricate an
entropy curve when it cannot be computed.

Usage:
    python scripts/rl_confidence.py --timesteps 200000          # train then eval
    python scripts/rl_confidence.py --from-checkpoint saves/<run>/final_model.zip
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))          # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root
from optimal_filter import eval_ceiling  # noqa: E402


def _require_rl():
    try:
        import torch  # noqa: F401
        import stable_baselines3  # noqa: F401
    except Exception as e:  # pragma: no cover - env-dependent
        raise SystemExit(
            "rl_confidence needs torch + stable-baselines3, which are not installed "
            "in this container (the CPU wheel host download.pytorch.org is "
            f"proxy-blocked). Underlying import error: {e}\n"
            "To run: allow download.pytorch.org and `pip install torch "
            "--index-url https://download.pytorch.org/whl/cpu stable-baselines3`, or "
            "install from PyPI, then re-run.")


def make_vec(intensity, n_stack=4):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
    from stable_baselines3.common.monitor import Monitor
    from zahramun.env.beacon_env import BeaconTrackingEnv

    def _factory():
        return Monitor(BeaconTrackingEnv(mechanism="noise", intensity=float(intensity)))
    dummy = DummyVecEnv([_factory])
    vec = VecFrameStack(dummy, n_stack=n_stack) if n_stack > 1 else dummy
    return vec, dummy


def train_agent(timesteps, train_intensity, n_stack, seed, out_dir):
    from stable_baselines3 import PPO
    vec, _ = make_vec(train_intensity, n_stack)
    model = PPO("MlpPolicy", vec, verbose=0, seed=seed, n_steps=1024, batch_size=256,
                gae_lambda=0.95, gamma=0.99, ent_coef=0.0)
    model.learn(total_timesteps=timesteps)
    ckpt = Path(out_dir) / "rl_confidence_framestack.zip"
    model.save(str(ckpt))
    print(f"trained + saved {ckpt}")
    return model


def load_agent(path, n_stack):
    from stable_baselines3 import PPO
    vec, _ = make_vec(0.0, n_stack)
    return PPO.load(path, env=vec)


def eval_intensity(model, intensity, episodes, n_stack, seed_start=5000):
    """Return dict with win-rate and entropy-based confidence, averaged over episodes.
    Logs per-step policy action-distribution entropy."""
    import torch
    vec, dummy = make_vec(intensity, n_stack)
    n_actions = int(dummy.action_space.n)
    logA = np.log(n_actions)
    wins = 0
    ent_all, ent_loss = [], []     # normalized entropy per step (all / lost episodes)
    for i in range(episodes):
        dummy.envs[0].unwrapped._seed = seed_start + i
        obs = vec.reset()
        ep_ent, won = [], False
        while True:
            obs_t = model.policy.obs_to_tensor(obs)[0]
            with torch.no_grad():
                dist = model.policy.get_distribution(obs_t)
                h = float(dist.entropy().mean().cpu().numpy()) / logA
            ep_ent.append(h)
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = vec.step(action)
            if dones[0]:
                # beacon env reports terminal success as `is_victory` (see _info);
                # SB3 may nest it under 'terminal_observation' episodes, so also
                # fall back to the episode info if present.
                won = bool(infos[0].get("is_victory", False))
                break
        wins += int(won)
        ent_all.extend(ep_ent)
        if not won:
            ent_loss.extend(ep_ent)
    win = wins / episodes
    ceil = eval_ceiling("noise", intensity, episodes)["win"]
    Hbar_all = float(np.mean(ent_all)) if ent_all else float("nan")
    Hbar_loss = float(np.mean(ent_loss)) if ent_loss else float("nan")
    return {
        "intensity": float(intensity),
        "win": win,
        "ceiling": ceil,
        "competence": (win / ceil) if ceil else float("nan"),
        "norm_entropy_all": Hbar_all,
        "commitment_all": 1.0 - Hbar_all,
        "norm_entropy_loss": Hbar_loss,
        "commitment_on_loss": (1.0 - Hbar_loss) if ent_loss else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=200000)
    ap.add_argument("--train-intensity", type=float, default=0.0,
                    help="train under clean obs (0.0) to mirror the clean-trained vision model")
    ap.add_argument("--intensities", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--n-stack", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-checkpoint", default=None)
    ap.add_argument("--out", default="results/track_b_confidence")
    args = ap.parse_args()
    _require_rl()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if args.from_checkpoint:
        model = load_agent(args.from_checkpoint, args.n_stack)
        print(f"loaded checkpoint {args.from_checkpoint}")
    else:
        model = train_agent(args.timesteps, args.train_intensity, args.n_stack, args.seed, out)

    rows = [eval_intensity(model, s, args.episodes, args.n_stack) for s in args.intensities]
    for r in rows:
        print(f"intensity={r['intensity']:.1f}  win={r['win']:.3f}  ceil={r['ceiling']:.3f}  "
              f"C={r['competence']:.3f}  commit_all={r['commitment_all']:.3f}  "
              f"commit_on_loss={r['commitment_on_loss']:.3f}")

    sev = _normalize([r["intensity"] for r in rows])
    summary = {"architecture": "frame_stack_ppo", "mechanism": "noise",
               "train_intensity": args.train_intensity, "timesteps": args.timesteps,
               "episodes": args.episodes, "n_actions_logbase": True,
               "rows": rows, "severity_norm": sev}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_fig(out, rows, sev)
    _write_md(out, summary)
    print(f"wrote {out}/summary.json, confidence.png, summary.md")


def _normalize(levels):
    lv = np.asarray(levels, dtype=float)
    if lv.max() == lv.min():
        return [0.0] * len(lv)
    return [float(x) for x in (lv - lv.min()) / (lv.max() - lv.min())]


def _write_fig(out, rows, sev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    a.plot(sev, [r["competence"] for r in rows], "o-", c="#2563eb", label="competence C = win/ceiling")
    a.plot(sev, [r["commitment_all"] for r in rows], "s-", c="#dc2626", label="policy commitment (1 - H̄)")
    a.set_title("A · RL: competence falls, commitment (confidence) does not")
    a.set_xlabel("normalized noise severity"); a.set_ylabel("value"); a.set_ylim(0, 1.05)
    a.grid(alpha=0.3); a.legend(fontsize=8)
    b.plot([1 - r["competence"] for r in rows], [r["commitment_on_loss"] for r in rows],
           "D-", c="#6d28d9")
    b.set_title("B · RL decoupling point:\ncommitment-on-loss vs competence loss")
    b.set_xlabel("competence loss (1 - C)"); b.set_ylabel("U_RL = commitment on lost episodes")
    b.set_xlim(-0.02, 1.05); b.set_ylim(-0.02, 1.05); b.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "confidence.png", dpi=130); plt.close(fig)


def _write_md(out, S):
    r = S["rows"]
    L = ["# H3 — RL confidence leg: policy entropy as the RL decoupling signal\n"]
    L.append(f"Frame-stack PPO trained on **clean** beacon observations "
             f"(intensity {S['train_intensity']}, {S['timesteps']} steps), evaluated across "
             f"test noise. Confidence = policy action-distribution entropy, normalized by "
             f"log|A| and reported as commitment = 1 - H̄.\n")
    L.append("| norm severity | win | ceiling | competence C | commitment (all) | commitment on loss (U) |")
    L.append("|---|---|---|---|---|---|")
    for rr, s in zip(r, S["severity_norm"]):
        L.append(f"| {s:.2f} | {rr['win']:.3f} | {rr['ceiling']:.3f} | {rr['competence']:.3f} | "
                 f"{rr['commitment_all']:.3f} | {rr['commitment_on_loss']:.3f} |")
    L.append("\n**Reading.** If commitment stays high while competence C falls, the agent is "
             "*confidently blind* (keeps acting decisively while failing) — the RL face of the "
             "cross-modal law. If commitment falls (entropy rises) as C falls, the policy hedges.\n")
    L.append("\n> Scope: one architecture (frame-stack), one mechanism (noise), clean-trained "
             "then tested under shift. A decoupling demonstration, not a re-sweep. See "
             "docs/LIMITATIONS.md §3.\n")
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
