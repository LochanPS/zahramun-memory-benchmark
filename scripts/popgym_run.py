#!/usr/bin/env python3
"""External validity on POPGym: does the filtering-vs-retention dichotomy from
BeaconTrackingEnv reproduce on an independent, published POMDP benchmark?

Self-contained train+eval for one (env, agent, seed) cell. Metric = mean
episodic return over eval episodes (POPGym's own normalised reward; for
RepeatPrevious this is accuracy of the k-step recall, for CartPole it is
survival). Appends one row to a CSV. Resumable: skips a cell already present.

Agents (same memory axis as the beacon study):
  mlp    - PPO, no memory
  stack4 - PPO + VecFrameStack(4), bounded window
  lstm   - RecurrentPPO, recurrence
  xf     - PPO + WindowTransformerExtractor(16), attention over a window

Usage:
  python scripts/popgym_run.py --env popgym-RepeatPreviousMedium-v0 \
      --agent lstm --seed 0 --timesteps 1000000 --eval-episodes 100 \
      --out results/popgym/results.csv
"""
from __future__ import annotations
import os, sys, csv, argparse, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import popgym  # noqa: F401  (registers popgym-* envs)
import gymnasium as gym
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from zahramun.models.transformer_extractor import WindowTransformerExtractor

FIELDS = ["env", "agent", "seed", "timesteps", "mean_return", "std_return",
          "n_episodes"]
STACK = {"stack4": 4, "xf": 16}


def make_flat_env(env_id, seed):
    def _f():
        e = gym.make(env_id)
        e = FlattenObservation(e)   # Discrete/MultiDiscrete -> one-hot Box
        e.reset(seed=seed)
        return e
    return _f


def build_model(agent, env_id, seed, log):
    common = dict(learning_rate=3e-4, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                  clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                  device="cpu", verbose=0, seed=seed)
    n_envs = 4
    vec = DummyVecEnv([make_flat_env(env_id, seed + i) for i in range(n_envs)])
    k = STACK.get(agent, 1)
    if k > 1:
        vec = VecFrameStack(vec, n_stack=k)

    if agent == "lstm":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO(
            "MlpLstmPolicy", vec, n_steps=512, batch_size=64, **common,
            policy_kwargs=dict(net_arch=[128], lstm_hidden_size=256,
                               n_lstm_layers=1, shared_lstm=False,
                               enable_critic_lstm=True))
    elif agent == "xf":
        model = PPO(
            "MlpPolicy", vec, n_steps=2048, batch_size=64, **common,
            policy_kwargs=dict(
                net_arch=[128],
                features_extractor_class=WindowTransformerExtractor,
                features_extractor_kwargs=dict(
                    n_stack=16, d_model=64, nhead=4, num_layers=2,
                    dim_feedforward=128, features_dim=128)))
    else:  # mlp, stack4
        arch = [512, 256] if agent == "stack4" else [256, 256]
        model = PPO("MlpPolicy", vec, n_steps=2048, batch_size=64, **common,
                    policy_kwargs=dict(net_arch=arch))
    return model


def evaluate(model, agent, env_id, seed, episodes):
    k = STACK.get(agent, 1)
    vec = DummyVecEnv([make_flat_env(env_id, seed + 10_000)])
    if k > 1:
        vec = VecFrameStack(vec, n_stack=k)
    recurrent = (agent == "lstm")
    returns = []
    for _ in range(episodes):
        obs = vec.reset()
        state, done, tot = None, False, 0.0
        ep_start = np.ones((1,), dtype=bool)
        while not done:
            if recurrent:
                act, state = model.predict(obs, state=state,
                                           episode_start=ep_start,
                                           deterministic=True)
            else:
                act, _ = model.predict(obs, deterministic=True)
            obs, rew, dones, _ = vec.step(act)
            tot += float(rew[0]); done = bool(dones[0]); ep_start = dones
        returns.append(tot)
    return float(np.mean(returns)), float(np.std(returns))


def already_done(out, env_id, agent, seed):
    if not os.path.exists(out):
        return False
    with open(out) as f:
        for r in csv.DictReader(f):
            if (r["env"] == env_id and r["agent"] == agent
                    and int(r["seed"]) == seed):
                return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--agent", required=True, choices=["mlp", "stack4", "lstm", "xf"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.resume and already_done(args.out, args.env, args.agent, args.seed):
        print(f"skip (done): {args.env} {args.agent} s{args.seed}")
        return

    t0 = time.time()
    model = build_model(args.agent, args.env, args.seed, None)
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    mean_r, std_r = evaluate(model, args.agent, args.env, args.seed,
                             args.eval_episodes)
    row = dict(env=args.env, agent=args.agent, seed=args.seed,
               timesteps=args.timesteps, mean_return=round(mean_r, 4),
               std_return=round(std_r, 4), n_episodes=args.eval_episodes)
    write_header = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"done: {args.env} {args.agent} s{args.seed} -> "
          f"mean_return={mean_r:.3f} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
