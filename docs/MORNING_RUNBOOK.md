# Morning Runbook — Experiment A (clean, one-session run)

Goal: produce the defensible H1/H2 result and deliverables in a single coherent session.
Everything below assumes a possibly-fresh container. All training commands use
`OMP_NUM_THREADS=1 …` to avoid CPU thread oversubscription (≈16× slowdown without it).

Branch: `claude/festive-fermat-rg0ooj`. Do not commit to any other branch.

---

## Step 0 — Environment (only if `.venv` is missing — fresh container)

```bash
cd /home/user/zahramun-memory-benchmark
python -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt tensorboard
.venv/bin/pip install -e .
```

Notes: torch installs from the **default PyPI index** (download.pytorch.org is
proxy-blocked here; the CPU wheel is correct — training is pinned to `device="cpu"`).

Set the thread guard once per shell:
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

## Step 1 — Sanity

```bash
.venv/bin/python -m zahramun.tests.test_env_sanity     # expect 5/5
```

## Step 2 — Start from a clean slate (prevents stale-checkpoint contamination)

```bash
rm -rf results/partial saves/checkpoints
```
Why: checkpoints from a *different code version* have the same observation size (989),
so `load()` does NOT catch the mismatch — a resumed model can be silently from an older
semantics (this exact bug produced a flat ~9% MLP curve earlier). Always start the
canonical run with no checkpoints present.

## Step 3 — De-risk gate (~75 min, 4 cells) — DO NOT SKIP

Train the two agents at the easy and hard ends, seed 0, full fidelity:
```bash
.venv/bin/python scripts/run_sweep.py --experiment A \
  --agents ppo recurrent_ppo --levels 90 15 --seeds 0 \
  --ablation perception_only --timesteps 200000 --episodes 50 --jobs 4
```
Then read the four cells:
```bash
for f in results/partial/*.csv; do
  echo -n "$(basename "$f"): win="; \
  awk -F, 'NR>1{s+=$8;n++} END{printf "%.2f (n=%d)\n", s/n, n}' "$f"; done
```
(Column 8 is `win`; the header lists the schema.)

**Decision gate** (see `docs/RESEARCH_DEFENSE.md §5`):

| Observation | Meaning | Action |
|---|---|---|
| `ppo_static90` ≈ 0.7–0.9 **and** `recurrent_ppo_static15` clearly > `ppo_static15` | memory helps; LSTM trainable | **GO → Step 4** |
| `recurrent_ppo_static90` ≪ `ppo_static90` | LSTM undertrained | raise `--timesteps` (e.g. 300k) for LSTM, re-check |
| `recurrent_ppo_static15` ≈ `ppo_static15` ≈ 0 | memory doesn't help this regime | stop; revisit degradation design (make noise more integrable) before full sweep |

Expected (from the compass-error gradient, RESEARCH_DEFENSE §): static90 compass is
exact → ~0.85 win for both; static15 compass ≈ ±3 tiles fresh noise → MLP low, LSTM
higher. If that holds, GO.

## Step 4 — Full sweep (~4.5 h) — resumes, skips the 4 de-risk cells

```bash
.venv/bin/python scripts/run_sweep.py --experiment A \
  --agents ppo recurrent_ppo frame_stack_ppo --levels 90 70 50 30 15 --seeds 0 1 2 \
  --ablation perception_only --timesteps 200000 --episodes 50 --jobs 4 --resume
```
Keep the session alive (Monitor on the sweep log) so the container does not idle-suspend.
On completion it writes `results/results.csv`.

## Step 5 — Figures, table, RESULTS.md, commit

```bash
.venv/bin/python scripts/plots.py                 # -> results/figures/fig1_win_rate.png, fig3_revisit.png
.venv/bin/python scripts/aggregate_table.py       # -> results/table.md + H1/H2 reading (stdout)
```
Then write `RESULTS.md` (headline H1/H2 verdict, the table, the figures, honest limits
from RESEARCH_DEFENSE §7), update `EXPERIMENTS.md`/`README.md` status to reflect the
eased config + compass, and commit:
```bash
git add -f results/results.csv results/figures/*.png
git add RESULTS.md docs/ scripts/aggregate_table.py
git commit -m "Experiment A results: H1/H2 under the Memory Drought"
git push
```

## Cleanup before the final portfolio push
- Remove the temporary disabled SessionStart hook (`.claude/hooks/session-start.sh`) and
  its registration in `.claude/settings.json` — it was a restart-resilience aid, not part
  of the benchmark.
- Pin `requirements.txt` with `pip freeze` for reproducibility (EXPERIMENTS.md §6.7).

## Optional supplementary (cheap, strengthens the report)
- A small figure of **compass error vs level** (the monotonic IV-validation table in
  RESEARCH_DEFENSE) — script sketch in `scratch`/can be added to `plots.py`.
