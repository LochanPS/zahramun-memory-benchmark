#!/usr/bin/env bash
# =============================================================================
# reproduce.sh — one entry point to regenerate the whole study end to end.
#
# The study has three empirical pillars plus a synthesis:
#   B  RL memory under degradation (BeaconTrackingEnv vs Bayes-optimal filter)
#   C  Vision reliability (EuroSAT land-cover: ResNet + synthetic axes + EuroSAT-C)
#   E  RAG calibration/abstention (SQuAD2 answerable/unanswerable, real LLMs)
#   T  Theory (exact Gaussian-mixture toy; keyless, <1 min)
#   S  Cross-modal synthesis (report-card + figures tying B/C/E together)
#
# This script is a MAP, not magic: each pillar is independent and has a very
# different cost. Run one at a time. Pass pillars as args; default lists help.
#
#   bash reproduce.sh env         # build the venv (fresh container only)
#   bash reproduce.sh C           # Track C vision depth run  (~2-3 h CPU)
#   bash reproduce.sh S           # synthesis (seconds; needs B/C/E outputs on disk)
#   bash reproduce.sh C S         # chain them
#
# HONEST COST NOTES (measured on a ~4-core CPU cloud box):
#   B (full, all mechanisms, >=5 seeds) ...... nights of CPU; see notes below.
#   C (3-seed ResNet depth) .................. ~2-3 h; resume-safe (per-seed cache).
#   E (per model, real API) .................. minutes, but needs an API key +
#                                              respects a rate-limit interval.
#   S (synthesis) ............................ seconds; pure post-processing.
#
# NOTHING here needs a GPU (training is pinned to CPU). No secrets are stored in
# this repo: Track E reads its API key from an environment variable at run time.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
# Thread guard: without it, CPU PPO/torch oversubscribe and run ~16x slower.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
       OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
PY="${PY:-python}"

run_env() {
  echo ">> [env] building .venv (torch CPU wheel from DEFAULT PyPI; pytorch.org is proxy-blocked here)"
  $PY -m venv .venv
  .venv/bin/pip install -U pip
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install -e .
  echo ">> [env] done. Activate with: source .venv/bin/activate"
}

run_B() {
  echo ">> [B] Track B — beacon memory x degradation vs Bayes-optimal ceiling"
  echo "   Agents: ppo(MLP) recurrent_ppo(LSTM) frame_stack_ppo(stack4) transformer_ppo(xf)"
  echo "   Fast agents (MLP/stack4) train @150k steps; long-memory (LSTM/xf) @400k."
  echo "   Each mechanism writes its own CSV, then beacon_report.py builds the figure+findings."
  echo
  echo "   Canonical per-mechanism command (FILTERING axes: noise mask decay drift):"
  echo "     $PY scripts/run_sweep.py --env beacon --mechanism noise \\"
  echo "        --agents ppo frame_stack_ppo recurrent_ppo transformer_ppo \\"
  echo "        --seeds 0 1 2 3 4 --timesteps 150000 --episodes 50 \\"
  echo "        --out results/results_noise.csv --resume"
  echo "   RETENTION axis uses --mechanism blackout (ceiling 1.0 at every horizon)."
  echo "   Report per mechanism (reads results/results_<mech>.csv):"
  echo "     $PY scripts/beacon_report.py --mechanism noise --results results/results_noise.csv"
  echo
  echo "   This pillar is CPU-nights at full seed counts. For the seed-bump recipe"
  echo "   (resume-safe, nightly chunks), see scripts/seed_bump_local.sh and"
  echo "   docs/MORNING_RUNBOOK.md. Canonical CSVs already live in results/results_*.csv."
  echo "   >> Not auto-run here (cost). Copy a command above to reproduce one mechanism."
}

run_C() {
  echo ">> [C] Track C — EuroSAT vision reliability (depth: ResNet + EuroSAT-C + calibration)"
  echo "   Resume-safe: each seed caches to results/track_c_depth/_seed<n>.json; a restart"
  echo "   with the SAME command retrains only the seeds that never cached."
  $PY scripts/track_c_depth.py --seeds 0 1 2 --epochs 25 --subsample 0 --threads 4 \
      --out results/track_c_depth
  echo ">> [C] first-pass CNN (optional, lighter): scripts/track_c_vision.py"
}

run_E() {
  echo ">> [E] Track E — RAG calibration/abstention (real LLMs)"
  if [ -z "${OPENAI_API_KEY:-}${TRACK_E_API_KEY:-}" ]; then
    echo "   !! No API key in env (OPENAI_API_KEY / TRACK_E_API_KEY). Track E needs a real"
    echo "      endpoint. Set the key for your provider, then re-run. Never commit keys."
  fi
  echo "   SQuAD fixtures: $PY scripts/track_e_import_squad.py --n 220 --out track_e/data/squad_n220.jsonl"
  echo "   Named providers live in scripts/track_e_providers.py (cohere|gemini|groq|github)."
  echo "   n>=200 calibration per model (keys injected per host by the proxy):"
  echo "     $PY scripts/track_e_calibration.py --provider gemini --items 200 --seeds 1 \\"
  echo "        --dataset track_e/data/squad_n220.jsonl --out results/track_e_calibration_gemini_n200"
  echo "   Pool quota across hosts for one model with --rotation groq,github (same model)."
  echo "   On disk: command-a-03-2025 (n=20 complete), gemini-3.5-flash-lite (n=200 standard;"
  echo "   abstain regime quota-halted). Free-tier caps bound n, not methodology."
  echo "   >> Not auto-run here (needs API keys + respects --min-interval rate limiting)."
}

run_T() {
  echo ">> [T] Theory — exact Gaussian-mixture toy (confident blindness + temperature bound)"
  echo "   Keyless, <1 min CPU. Confirms docs/THEORY.md Prop 1 + Prop 2."
  $PY scripts/theory_toy.py --out results/theory
  echo "   (RL confidence leg (H3, run — results/track_b_confidence/ committed): needs torch/sb3"
  echo "    and the frame-stack-PPO checkpoints under saves/ (gitignored; retrain via the Track B"
  echo "    noise sweep). Per seed: $PY scripts/rl_confidence.py --from-checkpoint <saves/...>;"
  echo "    then aggregate: $PY scripts/rl_confidence_aggregate.py)"
}

run_S() {
  echo ">> [S] Cross-modal synthesis — report-card + figures (C1/C2/C3)"
  echo "   First recompute Track B ceilings from raw (so the synthesis is reproducible, not curated):"
  $PY scripts/track_b_ceilings.py --episodes 200 || echo "   (ceiling recompute needs gymnasium; falls back to curated)"
  echo "   Reads Track C + Track E JSON live; Track B from results/track_b_ceilings.json (curated fallback)."
  $PY scripts/synthesize_reliability.py --out results/synthesis
  $PY scripts/crossmodal_law.py --out results/synthesis
}

[ "$#" -eq 0 ] && { grep -E '^#( | =)' "$0" | sed 's/^# \{0,1\}//'; exit 0; }
for pillar in "$@"; do
  case "$pillar" in
    env) run_env ;;
    B)   run_B ;;
    C)   run_C ;;
    E)   run_E ;;
    T)   run_T ;;
    S)   run_S ;;
    *) echo "unknown pillar '$pillar' (use: env B C E T S)"; exit 2 ;;
  esac
done
