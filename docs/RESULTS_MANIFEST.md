# RESULTS MANIFEST

Every committed result artifact, the exact command that produces it, its seed
count, and the one-line claim it supports. This is the audit trail: if a number
appears in a figure, a report, or the live site, it traces back to a row here.

Conventions: all commands assume repo root, `PYTHONPATH=.`, and the thread guard
`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`. `reproduce.sh <pillar>` wraps these.
Training is CPU-only (no GPU anywhere). No API keys live in the repo.

---

## Current study — notes and second looks

Rules are in the matching plan, written before the run. Gemma runs use a free hosted service and `CACHE_DIR` for stored replies.

| artifact | produced by | plan → results | shows |
|---|---|---|---|
| `results/second_look/summary_free.json` | `second_look/run_free.py`, `analyze_free.py` | `PLAN3` → `RESULTS3` | free-text notes: separate notes beat a rewritten one in two small models; not shown in Gemma |
| `results/second_look/summary_when.json` | `second_look/when.py`, `analyze_when.py` | `PLAN4` → `RESULTS4` | the loss follows the quality of the first view |
| `results/second_look/summary_confirm.json` | `second_look/confirm.py`, `analyze_confirm.py` | `PLAN6` → `RESULTS6` | indoor confirmation; one no-harm rule missed, so not confirmed |
| `results/second_look/summary_remember.json` | `second_look/remember.py`, `analyze_remember.py` | `PLAN7` → `RESULTS7` | labelled notes: no help in small models, narrow gain in Gemma |
| `results/second_look/summary_repeat.json` | `second_look/repeat.py`, `analyze_repeat.py` | `PLAN8` → `RESULTS8` | repeat on 240 fresh places: the label helps Gemma (+.121), and its content matters |
| `results/self_sealing/summary.json` | `self_sealing/pilot.py`, `analyze.py` | `self_sealing/PLAN` → `RESULTS` | full notes beat bare verdicts for a planner; wrong notes do not survive more than under a rule |
| `results/self_sealing/summary_plan2.json` | `self_sealing/pilot.py … plan2`, `analyze2.py` | `self_sealing/PLAN2` → `RESULTS2` | the view label missed its rule in the deciding model; a list of looks did better in both |
| `results/planted/summary.json` | `planted/plant.py`, `analyze.py` | `planted/PLAN` → `RESULTS` | planted objects do not reveal blind spots: dropped |
| `paper/figure1.png` | `paper/figure.py` | — | main figure |

---

## Pillar B — RL memory under degradation (BeaconTrackingEnv)

Thesis: against an analytic Bayes-optimal filter, extra memory capacity buys
nothing while the signal is continuously available (filtering), and is decisive
only for retention past a bounded window — and only for an architecture that can
be trained to use it (attention yes; PPO+LSTM no).

| artifact | produced by | seeds | shows |
|---|---|---|---|
| `results/results_noise.csv` | `scripts/run_sweep.py --env beacon --mechanism noise --agents ppo frame_stack_ppo recurrent_ppo transformer_ppo --timesteps 150000/400000 --episodes 50` | MLP/stack4 10; LSTM/xf 5 | filtering: agents fall to 0.2–0.6 while optimal holds ~1.0 |
| `results/results_mask.csv` | same, `--mechanism mask` | MLP/stack4 5; LSTM 5 | masking: large gap to ceiling; stack4 best learned agent |
| `results/results_decay.csv` | same, `--mechanism decay` | MLP/stack4 5; LSTM 3 | decay axis (secondary; LSTM held at 3 seeds — documented gap) |
| `results/results_drift.csv` | same, `--mechanism drift` | MLP/stack4 5; LSTM 3 | drift: the one axis whose optimal ceiling itself falls (1.00→0.47) |
| `results/results_blackout.csv`, `results/results_blackout_xf.csv` | same, `--mechanism blackout` | MLP/stack4 10; LSTM/xf 5 | **retention crossover**: only xf (16-step attn) retains past the window (H16 0.41 vs ~0.20) |
| `results/beacon_SUMMARY.md` | hand-curated from the above + `beacon_report.py` | — | the canonical Track B writeup + seed matrix + honesty notes |
| `results/beacon_<mech>_findings.md`, `results/figures/beacon_<mech>_winrate.png` | `scripts/beacon_report.py --mechanism <mech> --results results/results_<mech>.csv` | matches CSV | per-mechanism win-rate figure (per-seed error bars) + findings |

Note: fast agents (MLP/`ppo`, stack4/`frame_stack_ppo`) train @150k steps;
long-memory agents (LSTM/`recurrent_ppo`, xf/`transformer_ppo`) @400k (fair-budget
check — the extra budget did not rescue recurrence). Per-cell partials are
resume-safe; see `scripts/seed_bump_local.sh` and `docs/MORNING_RUNBOOK.md`.
Secondary-axis seed counts (LSTM decay/drift=3, xf mask/decay/drift=3) are a
deliberate prioritization: both headline axes rest on ≥5 seeds.

## Pillar C — Vision reliability (EuroSAT land-cover)

Thesis: a classifier stays confident as inputs degrade while accuracy collapses
("confidently blind"); a single clean-fit temperature fixes in-distribution ECE
but not distribution shift. Backbone-invariant (holds for a stronger ResNet).

| artifact | produced by | seeds | shows |
|---|---|---|---|
| `results/track_c_depth/summary.{json,md}` | `scripts/track_c_depth.py --seeds 0 1 2 --epochs 25 --subsample 0` | 3 | clean acc **0.973 ± 0.003**; worst-case ECE 0.013→0.911, conf-err 0.913 |
| `results/track_c_depth/track_c_eurosatc.png` | same | 3 | EuroSAT-C real corruptions: mean acc 0.410 vs 0.973 clean |
| `results/track_c_depth/track_c_tempscaling.png` | same | 3 | temp-scaling fails under shift (gaussian_noise ECE 0.748→0.756) |
| `results/track_c_depth/track_c_perclass.png` | same | 3 | per-class collapse under cloud (Residential/Forest hardest; Industrial/SeaLake robust) |
| `results/track_c/summary.{json,md}`, `*.png` | `scripts/track_c_vision.py` | 3 | first-pass 1-block CNN (clean ~0.75) — shows the pattern is not a backbone artifact |

Resume cache `results/track_c_depth/_seed*.json` is gitignored (intermediate);
the aggregates + figures above are the committed record. Caveat (stated in the
summary): one dataset, from-scratch/CPU-small, synthetic axes are proxies.

## Pillar E — RAG calibration & abstention (SQuAD2, real LLMs)

Thesis: models fail to abstain on unanswerable queries (confidently wrong); a
one-line abstain instruction rescues one model yet over-cautions another —
mitigation is model-specific.

| artifact | produced by | seeds | shows |
|---|---|---|---|
| `results/track_e_calibration/{summary.json,report.md}` | `scripts/track_e_calibration.py --model command-a-03-2025 --base-url <endpoint> --items 20 --seeds 3` | 3 | Cohere: standard wrong=1.00 on unanswerable → abstain-prompt abstain=1.00 (fix works) |
| `results/track_e_calibration_gemini/…` | same, `--model gemini-3.5-flash-lite` | 3 | Gemini: already abstains by default; abstain-prompt over-cautions answerable (acc 0.82→0.72) |
| `results/track_e_calibration_groq/…` | same, `--model openai/gpt-oss-20b` | partial | **incomplete** (free-tier quota halt) — excluded from synthesis by `complete` flag |
| `results/track_e_calibration_gemini_n200/{summary.json,report.md}` | `scripts/track_e_calibration.py --provider gemini --items 200 --seeds 1 --dataset track_e/data/squad_n220.jsonl` | 1 | **n=200** standard regime: gemini hedger confirmed at 10× (unanswerable abstain 1.00); abstain regime quota-halted at 448 calls |
| `scripts/track_e_providers.py`, `track_e/data/squad_n220.jsonl` | provider registry + 220-item SQuAD set | — | H4 harness: probed endpoints + rotation for n≥200; command-a n=200 blocked by Cohere trial cap (1000/mo) |
| `results/track_e*/report.md`, `results/track_e_model_comparison.md` | Track E diagnostic sweep (`track_e_real.py`, `track_e_compare_models.py`) | — | 6-knob retrieval-degradation diagnostic + oracle/closed-book ceilings |

API keys are read from the environment at run time, never committed. `--min-interval`
throttles to respect rate limits. Incomplete runs carry `complete:false` + a
`quota_note` and are filtered out of the synthesis automatically.

## Synthesis — cross-modal (Phase C)

| artifact | produced by | shows |
|---|---|---|
| `results/synthesis/reliability_reportcard.md` | `scripts/synthesize_reliability.py --out results/synthesis` | C2: the three pillars in one table + the unifying "cheap fix is insufficient/double-edged" insight |
| `results/synthesis/cross_modal_reliability.png` | same | C1: the shared degradation shape across B/C/E (normalized to [0,1] for shape only) |
| `results/synthesis/selective_prediction.png` | same | C3: confidence-vs-correctness failure (vision temp-scaling; RAG confidently-wrong rate) |
| `results/synthesis/crossmodal_law.{md,png}` | `scripts/crossmodal_law.py --out results/synthesis` | the headline law on one λ axis: Panel A competence falls, Panel B confidence does not follow (command-a top-right, gemini n=200 bottom-left) |
| `results/track_b_ceilings.json` | `scripts/track_b_ceilings.py --episodes 200` | **H5**: Track B win-rates + Bayes ceilings recomputed from raw CSVs + `optimal_filter` (max \|Δ\| vs curated 0.066) |
| `scripts/reliability_common.py` | — (imported by C + synthesis) | shared metrics: ECE, confident-error, risk-coverage/AURC, selective accuracy, bootstrap CIs |

## Theory & proof

| artifact | produced by | shows |
|---|---|---|
| `docs/THEORY.md` | — | DPI/Fano accuracy ceiling; Prop 1 (confident blindness is forced miscalibration); Prop 2 (single global temperature cannot fix heteroscedastic info-loss miscalibration, proved); POMDP parallel |
| `results/theory/toy_temperature.{md,png,json}` | `scripts/theory_toy.py` | **H2**: exact Gaussian-mixture toy confirming Prop 1 (conf-err 0.006→0.38) and Prop 2 (global T=1.64 fails; oracle T 1.77→15.4; residual ECE vs spread r=0.99) |
| `results/track_b_confidence/…` | `scripts/rl_confidence.py --from-checkpoint <saves/…>` per seed, then `scripts/rl_confidence_aggregate.py` | **H3** (run, 3 seeds): RL policy-commitment U for Panel B — win-rate 0.92→0.70, commitment 0.60→0.71 under noise. Needs torch/sb3; reproducing the raw eval needs the frame-stack-PPO checkpoints (gitignored `saves/`; retrain via the Track B noise sweep), but the aggregate `summary.json` is committed |
| `docs/LIMITATIONS.md` | — | **H7**: itemized reviewer critique, severity + fix status for each weakness |

Honesty contract (printed into the report-card): these are three different tasks
with non-comparable absolute metrics; normalization in the figure is for shape
only; **no single cross-modal scalar is computed or claimed.** Track B numbers in
the synthesis are now **recomputed from raw** (`results/track_b_ceilings.json`, H5)
with the curated `results/beacon_SUMMARY.md` values kept as a cross-check; Track C
and Track E numbers are read live from their result JSON.

## Damage-aware confidence (pilot)

| artifact | produced by | seeds | shows |
|---|---|---|---|
| `results/track_c_damage_aware/eurosat_scratch.{md,json}` | `notebooks/colab_damage_aware.py --dataset eurosat --backbone scratch --seeds 0 1 2 --hold noise` | 3 | weakest-link check (LINK) cuts silent errors on unseen noise 0.686 → 0.073; output-only fixes do not change them (development set) |
| `docs/assets/damage_aware_eurosat_scratch.png` | `scripts/plot_damage_aware.py` | 3 | main figure, gains and costs by kind of damage |
| `results/track_c_damage_aware/pilot_log.txt` | `scripts/damage_gate_pilot.py 8` | 3 | per-image damage detection: feature distance AUROC 0.82 on noise, ensemble disagreement 0.44–0.48 |
| `results/track_e_evidence_checks/` | `scripts/rag_evidence_checks.py 0 1 4`, then `scripts/rag_evidence_checks_report.py` | 1 | RAG pilot: reading the passage catches broken evidence; no check catches on-topic passages without the answer |
| `results/decision_change_pilot/` | `scripts/decision_change_agent.py`, `scripts/decision_change_rag.py` and their `_report.py` | 4 agents, 1 language model | exploratory: predicting a change of decision helps on familiar damage, not reliably on new damage |
| `results/track_c_damage_aware/resisc45_resnet50.md` | `notebooks/colab_damage_aware.py` (defaults, Colab T4) | 5 | confirmation run: LINK and DAH fail on noise; the per-seed `.json` is not in the repository yet |
| `results/decision_risk/agent_*` | `scripts/decision_risk_agent.py 0..3`, then `report` | 4 agents | decision-risk check fails its fixed rule on the memory agent |
| `results/decision_risk/vision_*` | `scripts/decision_risk_vision.py 0..2`, then `report` | 3 | decision-risk check passes its fixed rule on EuroSAT, development data only |
