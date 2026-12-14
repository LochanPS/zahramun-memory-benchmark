#!/usr/bin/env bash
# Bring the beacon result to 10 seeds for EVERY agent (incl. LSTM + Transformer)
# on noise + blackout, on your own machine.
#
# Why local: this is CPU-bound tiny-net PPO. It runs on any ~4-core laptop at
# roughly the same speed as the cloud box — a consumer GPU (e.g. RTX 3050/4GB)
# barely helps SB3 PPO on small nets. No cloud credits needed.
#
# It is resume-safe (per-cell partials under results/sweep_*/partial/, committed
# to git): stop and restart freely, nothing is lost, and already-done cells are
# skipped instantly. The final cp re-merges ALL partials (old + new), so existing
# seeds are preserved — verified byte-identical on a fresh clone.
#
# MEASURED COST (4-core CPU box, 2026-12-14): LSTM/Transformer @400k are
# ~100 min/cell. The fast agents (MLP/frame-stack @150k) are ALREADY at 10 seeds
# and are skipped instantly, so they cost nothing here. What remains to run:
#   - LSTM (recurrent_ppo):   noise + blackout, seeds 3-9  = 2*5*7 = 70 cells
#   - Transformer (xf):       blackout seeds 3-9 (70? no: 5*7=35) + noise 7-9 (5*3=15)
# Roughly ~120 cells * ~100 min / JOBS. On a 4-core laptop that's ~2 nights.
# Do it in nightly chunks with SEEDS (resume picks up where you left off):
#   SEEDS="3 4 5"   bash scripts/seed_bump_local.sh   # night 1
#   SEEDS="6 7 8 9" bash scripts/seed_bump_local.sh   # night 2
# Stopping at 5 seeds (SEEDS="3 4") already lets us report CIs on the long-memory
# arms; 10 matches the fast agents exactly.
#
# Requires the training stack: gymnasium, stable-baselines3==2.9.2, sb3-contrib,
# tensorboard, and a CPU torch wheel from the DEFAULT PyPI index (NOT pytorch.org,
# which the agent proxy blocks):
#   pip install torch stable-baselines3==2.9.2 sb3-contrib tensorboard
#
# Usage:
#   bash scripts/seed_bump_local.sh                 # noise + blackout, new seeds 3-9
#   SEEDS="3 4" bash scripts/seed_bump_local.sh     # just reach 5 seeds (enough for CIs)
#   JOBS=8 bash scripts/seed_bump_local.sh          # more parallelism if you have cores
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="${PY:-python}"
# Default to the NEW seeds only (0-2 already exist; resume would skip them anyway).
SEEDS="${SEEDS:-3 4 5 6 7 8 9}"
JOBS="${JOBS:-4}"

run_bump(){ # mechanism levels agents seeds timesteps sweepdir outfile
  local m="$1" lv="$2" ag="$3" sd="$4" ts="$5" dir="$6" out="$7"
  mkdir -p "$dir"
  echo ">> bump $m [$ag] seeds=$sd @${ts}"
  "$PY" scripts/run_sweep.py --env beacon --mechanism "$m" --levels $lv \
      --agents $ag --seeds $sd --ablation perception_only \
      --timesteps "$ts" --episodes 50 --jobs "$JOBS" --resume --out "$dir/results.csv"
  cp "$dir/results.csv" "$out"      # sweep dir accumulates every agent run into it
  echo ">> $out now $(wc -l < "$out") lines"
}

for spec in "noise:0 1 2 3 4" "blackout:0 2 4 8 16"; do
  m="${spec%%:*}"; lv="${spec#*:}"
  # Fast agents (quick) + LSTM accumulate into the same sweep dir -> base file.
  run_bump "$m" "$lv" "ppo frame_stack_ppo" "$SEEDS" 150000 "results/sweep_$m" "results/results_$m.csv"
  run_bump "$m" "$lv" "recurrent_ppo"        "$SEEDS" 400000 "results/sweep_$m" "results/results_$m.csv"
  # Transformer into its own _xf file.
  run_bump "$m" "$lv" "transformer_ppo"      "$SEEDS" 400000 "results/sweep_${m}_xf" "results/results_${m}_xf.csv"
done

echo "Refreshing figures + findings..."
"$PY" scripts/beacon_report.py --mechanism noise    --results results/results_noise.csv
"$PY" scripts/beacon_report.py --mechanism blackout --results results/results_blackout.csv
"$PY" scripts/transformer_compare.py
echo "Done. Update the seed-count notes in results/beacon_SUMMARY.md (LSTM/Transformer now 10 seeds)."
