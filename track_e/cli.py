"""CLI — run the Track E sweep and emit the robustness profile.

    python -m track_e.cli --demo --mitigations
    python -m track_e.cli --dataset mydata.jsonl --seeds 10 --out results/track_e

Offline by default (SimulatedGenerator); zero API cost.
"""
from __future__ import annotations

import argparse
import json
import os

from . import mitigations
from .harness import run_baselines, run_sweep
from .report import aggregate, write_report

_HERE = os.path.dirname(__file__)
_EXAMPLE = os.path.join(_HERE, "data", "example_qa.jsonl")


def load_dataset(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main(argv=None):
    p = argparse.ArgumentParser(description="Track E — RAG degraded-retrieval harness")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--dataset", help="path to a QA jsonl (see data/example_qa.jsonl)")
    src.add_argument("--demo", action="store_true", help="use the bundled example dataset")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--mitigations", action="store_true",
                   help="also run the built-in mitigations and report gap recovery")
    p.add_argument("--out", default=os.path.join("results", "track_e"))
    args = p.parse_args(argv)

    path = args.dataset or (_EXAMPLE if args.demo else _EXAMPLE)
    dataset = load_dataset(path)
    seeds = range(args.seeds)

    baselines = run_baselines(dataset, seeds=seeds)
    baseline_records = run_sweep(dataset, seeds=seeds, mitigation=mitigations.NONE)

    mit_by_name = None
    if args.mitigations:
        mit_by_name = {}
        for cfg in mitigations.ALL:
            if cfg["name"] == "baseline":
                continue
            mit_by_name[cfg["name"]] = run_sweep(dataset, seeds=seeds, mitigation=cfg)

    report_path, csv_path = write_report(args.out, baseline_records, baselines, mit_by_name)

    from statistics import mean
    print(f"dataset: {path}  ({len(dataset)} items, {args.seeds} seeds)")
    print(f"oracle accuracy: {mean(baselines['oracle']):.2f}   "
          f"floor (closed-book): {mean(baselines['floor']):.2f}")
    print(f"report -> {report_path}")
    print(f"csv    -> {csv_path}")


if __name__ == "__main__":
    main()
