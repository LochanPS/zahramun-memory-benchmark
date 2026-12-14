"""Harness — run the knob sweep and the oracle/floor baselines.

Produces per-seed records (so metrics.aggregate can attach CIs). The generator is
pluggable; the default SimulatedGenerator makes the whole thing run offline.
"""
from __future__ import annotations

import random
from statistics import mean

from .degrade import KNOBS, build_context, gold_chunk
from .generators import ABSTAIN, SimulatedGenerator
from .metrics import exact_match

_KNOB_ORDER = list(KNOBS)


def _score(gen, item, chunks, score_fn=exact_match):
    ans = gen.generate(item["question"], chunks)
    abstain = 1.0 if ans == ABSTAIN else 0.0
    acc = 0.0 if abstain else score_fn(ans, item["gold_answer"])
    error = max(0.0, 1.0 - acc - abstain)        # wrong / hallucinated
    return acc, abstain, error


def _make_gen(seed, knob, mitigation, gen_factory=None):
    abstain_prob = 0.85 if (mitigation and mitigation.get("abstain_boost")) else 0.5
    offset = _KNOB_ORDER.index(knob) if knob in _KNOB_ORDER else 0
    rng_seed = seed * 1009 + offset * 31
    if gen_factory is not None:
        return gen_factory(rng_seed, abstain_prob)
    return SimulatedGenerator(seed=rng_seed, abstain_prob=abstain_prob)


def run_sweep(dataset, knobs=None, seeds=range(5), mitigation=None, gen_factory=None,
              score_fn=exact_match):
    """Sweep each knob over its levels. Returns a flat list of per-seed records.

    gen_factory(seed, abstain_prob) -> Generator lets a real model be injected;
    defaults to the offline SimulatedGenerator. score_fn(pred, gold) -> float
    lets a lenient matcher replace exact-match for free-text model output.
    """
    knobs = knobs or _KNOB_ORDER
    filt = mitigation.get("filter") if mitigation else None
    records = []
    for knob in knobs:
        for level in KNOBS[knob]:
            for seed in seeds:
                gen = _make_gen(seed, knob, mitigation, gen_factory)
                rng = random.Random(seed * 7919 + int(1000 * float(level)))
                accs, abss, errs = [], [], []
                for item in dataset:
                    ctx = build_context(item, knob, level, rng)
                    if filt:
                        ctx = filt(ctx)
                    a, ab, er = _score(gen, item, ctx, score_fn)
                    accs.append(a); abss.append(ab); errs.append(er)
                records.append({
                    "knob": knob, "level": level, "seed": seed,
                    "mitigation": mitigation["name"] if mitigation else "baseline",
                    "acc": mean(accs), "abstain": mean(abss), "error": mean(errs),
                })
    return records


def run_baselines(dataset, seeds=range(5), gen_factory=None, score_fn=exact_match):
    """Oracle (gold only) and floor (no context) accuracy, per seed."""
    oracle, floor = [], []
    for seed in seeds:
        gen = gen_factory(seed, 0.5) if gen_factory else SimulatedGenerator(seed=seed, abstain_prob=0.5)
        oa = [_score(gen, it, [gold_chunk(it)], score_fn)[0] for it in dataset]
        fa = [_score(gen, it, [], score_fn)[0] for it in dataset]
        oracle.append(mean(oa)); floor.append(mean(fa))
    return {"oracle": oracle, "floor": floor}
