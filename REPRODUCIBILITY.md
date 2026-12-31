# PVLDB Reproducibility Guide

This document details the reproducibility protocol, expected runtimes, and artifact verification checklist for **COAT: Co-Optimizing Agent Trajectory Retrieval**.

## 1. Execution Modes

Every experiment script in `scripts/` supports three modes:

1. **Smoke Mode (`--smoke`)**: Runs the complete algorithmic pipeline (grammar engine, Stage 1–3 pruning, Phase I VAE training & masked decoding, Phase II Tanimoto structure GP + qLogNEHVI + pCN MCMC + all 5 optimizer baselines, Phase III 3D near-frontier relaxation + 5-family ensemble CV + linear utility & $\lambda$-sweep calibration + online serving, and cross-dataset transfer) on CPU over deterministic in-memory fixtures. Total wall-clock time: ~1 minute.
2. **Dry-Run Mode (`--dry-run`)**: Validates shell flags, environment resolution, and prints exact commands without executing compute or network calls.
3. **Full Mode (default)**: Executes full 50-evaluation exploration campaigns ($B=50$, full DEV profiling pools with 5% mini-batch early pruning, held-out TEST evaluation, 3 seeds, uniform `concurrent_episodes=16`) against live PostgreSQL 16 + `pgvector` (SQL-portable `edge_prop` graph traversal), vLLM, and AgentGym environment servers, with the experience store populated exclusively from TRAIN trajectories.

## 2. Expected Wall-Clock Runtimes

| Stage | `--smoke` (CPU) | Full Scale (2× RTX PRO 6000) |
| :--- | :--- | :--- |
| `scripts/prepare_data.sh` | < 5 s | ~25 min (download + embed + index) |
| `scripts/train_vae.sh` | ~5 s | ~20 min (1M plans, 15 epochs, $d=32$) |
| `scripts/exp1_memory_baselines.sh` | ~2 s | ~3–5 h (7 baselines × 3 benchmarks) |
| `scripts/exp2_plan_exploration.sh` | ~15 s | ~14.7–17.7 h per benchmark (COAT, $B=50$) |
| `scripts/exp3_dynamic_selection.sh` | ~10 s | ~5 min (DEV OOF CV + calibration, zero extra DEV rollouts; plus TEST evaluation) |
| `scripts/exp4_ablations.sh` | ~20 s | ~25 h per benchmark (all ablation arms) |
| `scripts/exp5_transfer.sh` | ~10 s | ~12–18 h (all 6 directed benchmark pairs) |
| `scripts/exp6_backbones.sh` | ~15 s | ~15–20 h per backbone across 3 benchmarks |

## 3. Reproducibility Notes and Tolerances

- **Decoding & Multi-Run Variance**: Agent rollouts use greedy decoding by default (`temperature=0.0`, `top_p=1.0`, configurable via `COAT_TEMPERATURE` / `configs/coat_default.json`). Within a single Phase II exploration campaign, Stage-2 prompt-hash materialization reuse caches identical `(formatted_prompt, task_id, model, decoding_cfg)` evaluations so duplicate plans avoid redundant rollouts. Across independent 3-run repetitions (`--runs 3`, Paper Table 11), concurrent vLLM continuous batching (`concurrent_episodes=16`, `data_parallel_size=2`) and GPU floating-point reduction non-associativity introduce small step-level tie-break drift over 10–30 step ReAct horizons (yielding ~0.007–0.025 quality SE even for fixed pipelines), alongside optimizer/router seed variance for COAT.
- **Data Isolation**: Each benchmark is split 75%/15%/10% into disjoint TRAIN, DEV, and TEST pools. The unified trajectory store is populated exclusively from the 75% TRAIN split. Offline Phase II plan exploration and Phase III predictor training / $\lambda^*$ calibration run exclusively on the 15% DEV split, so held-out 10% TEST tasks never enter the experience corpus, Phase II BO surrogates, or Phase III predictors. For Paper Table 5 and Figure 9, each method's DEV-discovered plans and predictors are evaluated once on held-out TEST to trace its 3D TEST Pareto frontier and extract matched-quality operating-point slices under Eq. (8).
- **Hardware Variance**: Absolute wall-clock latency ($L$) varies with GPU throughput and vLLM batching concurrency; relative speedups, token reductions, and quality rankings are stable across seeds.
- **SMAC3 Baseline**: Official `smac==2.4.1` and `ConfigSpace==1.2.2` are installed directly into `.venv` by `scripts/setup_env.sh` and `Dockerfile`. In `--mode full`, missing `smac` raises an immediate `ImportError`. Only CPU `--smoke` mode permits a lightweight scikit-learn Random Forest proxy when `smac` is unavailable (explicitly tagged with `"backend": "sklearn_rf_smoke_fallback"` in outputs).

## 4. Artifact Evaluation Checklist

- [x] Standalone repository with zero external local-path dependencies
- [x] All source files free of dead code, personal identifiers, and internal debug notes
- [x] Automated `scripts/smoke_test.sh` verifying syntax, imports, dry-runs, and full algorithmic execution of Phases I–III and Experiments 1–5
- [x] Declarative JSON configs under `configs/` and PostgreSQL 16 + `pgvector` (TriDB-compatible) schema under `sql/schema.sql`
- [x] Official download URLs for all benchmarks, trajectory corpora, models, and database extensions
