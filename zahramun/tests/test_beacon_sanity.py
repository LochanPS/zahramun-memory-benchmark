"""
Sanity checks for BeaconTrackingEnv — run without pytest:
    python -m zahramun.tests.test_beacon_sanity
"""

import numpy as np

from zahramun.env.beacon_env import BeaconTrackingEnv, MECHANISMS


def test_reset_obs_shape():
    env = BeaconTrackingEnv(seed=42)
    obs, info = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape, \
        f"Obs shape {obs.shape} != space {env.observation_space.shape}"
    assert env.observation_space.contains(obs), "Reset obs outside observation_space"
    print(f"  obs shape {obs.shape}  OK")


def test_step_cycle():
    env = BeaconTrackingEnv(seed=1, mechanism="noise")
    env.reset(seed=1)
    done = False
    steps = 0
    total = 0.0
    while not done and steps < 200:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs), f"Obs out of range at step {steps}"
        total += r
        done = term or trunc
        steps += 1
    assert done, "Episode neither terminated nor truncated within 200 steps"
    print(f"  {steps} steps, return={total:.2f}, done={done}  OK")


def test_oracle_solves_clean():
    """Greedy oracle on the clean mechanism must win almost always, fast."""
    wins, steps_to_win = 0, []
    for ep in range(30):
        env = BeaconTrackingEnv(seed=1000 + ep, mechanism="clean")
        env.reset(seed=1000 + ep)
        for t in range(env.max_steps):
            _, _, term, trunc, info = env.step(env.oracle_action())
            if term:
                wins += 1
                steps_to_win.append(t + 1)
                break
            if trunc:
                break
    assert wins >= 29, f"Oracle won only {wins}/30 on clean task"
    print(f"  oracle win {wins}/30, mean steps {np.mean(steps_to_win):.1f}  OK")


def test_oracle_robust_under_noise():
    """Oracle uses the TRUE position, so heavy noise must not stop it winning."""
    wins = 0
    for ep in range(30):
        env = BeaconTrackingEnv(seed=2000 + ep, mechanism="noise", intensity=3.0)
        env.reset(seed=2000 + ep)
        for t in range(env.max_steps):
            _, _, term, trunc, _ = env.step(env.oracle_action())
            if term:
                wins += 1
                break
            if trunc:
                break
    assert wins >= 29, f"Oracle won only {wins}/30 under noise (env/reward bug?)"
    print(f"  oracle win under noise {wins}/30  OK")


def test_degradation_visible():
    """clean -> zero localisation error; each noisy mechanism -> clearly positive."""
    errs = {}
    for mech in MECHANISMS:
        env = BeaconTrackingEnv(seed=7, mechanism=mech)
        env.reset(seed=7)
        for _ in range(60):
            _, _, term, trunc, info = env.step(env.action_space.sample())
            if term or trunc:
                break
        errs[mech] = info["mean_loc_error"]
    assert errs["clean"] < 1e-9, f"clean should be exact, got {errs['clean']}"
    for mech in ("noise", "mask", "decay", "drift"):
        assert errs[mech] > 0.1, f"{mech} should corrupt the signal, got {errs[mech]}"
    print("  loc-error by mechanism: " +
          ", ".join(f"{m}={errs[m]:.2f}" for m in MECHANISMS) + "  OK")


if __name__ == "__main__":
    tests = [
        test_reset_obs_shape,
        test_step_cycle,
        test_oracle_solves_clean,
        test_oracle_robust_under_noise,
        test_degradation_visible,
    ]
    print("Running BeaconTrackingEnv sanity tests...")
    passed = 0
    for t in tests:
        print(f"\n{t.__name__}")
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL: {e}")
    print(f"\n{passed}/{len(tests)} passed")
