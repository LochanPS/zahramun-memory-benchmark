#!/bin/bash
# Zahramun sweep auto-resume hook.
# On every (cloud) session start, if the Experiment-A sweep is incomplete and not
# already running, relaunch it with --resume. Combined with per-cell checkpointing
# in train.py, this lets the sweep survive container restarts without losing LSTM
# progress. TEMPORARY: remove this hook once results are committed.
set -uo pipefail

echo '{"async": true, "asyncTimeout": 600000}'

# Cloud sessions only.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
mkdir -p runs results/partial
LOG="runs/autoresume_sweep.log"

# Already finished? Nothing to do.
if [ "$(ls results/partial/*.csv 2>/dev/null | wc -l)" -ge 45 ]; then
  exit 0
fi

# Already running? Don't double-launch.
if pgrep -f "scripts/run_sweep.py" >/dev/null 2>&1; then
  exit 0
fi

# Ensure the venv exists and torch imports; rebuild if a fresh container lost it.
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import torch, sb3_contrib" >/dev/null 2>&1; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -q torch >/dev/null 2>&1
  pip install -q -r requirements.txt tensorboard >/dev/null 2>&1
  pip install -q -e . >/dev/null 2>&1
else
  . .venv/bin/activate
fi

# Relaunch the sweep (single-threaded workers; --resume skips finished cells and
# train.py resumes any partial cell from its latest checkpoint).
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python scripts/run_sweep.py --experiment A \
  --agents ppo recurrent_ppo frame_stack_ppo \
  --levels 90 70 50 30 15 --seeds 0 1 2 \
  --ablation perception_only --timesteps 300000 --episodes 50 \
  --jobs 4 --resume >> "$LOG" 2>&1 &

exit 0
