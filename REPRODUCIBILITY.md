# PVLDB Reproducibility Guide

This document details the reproducibility protocol, expected runtimes, and artifact verification checklist for **COAT: Co-Optimizing Agent Trajectory Retrieval**.

## 1. Execution Modes

Every experiment script in `scripts/` supports three modes:

1. **Smoke Mode (`--smoke`)**: Runs the complete algorithmic pipeline (grammar engine, Stage 1–3 pruning, Phase I VAE training & masked decoding, Phase II Tanimoto structure GP + qLogNEHVI + pCN MCMC + all 5 optimizer baselines, Phase III 5-family ensemble CV + OOF scale stabilization + $\lambda$-sweep replay + online serving, and cross-dataset transfer) on CPU over deterministic in-memory fixtures. Total wall-clock time: ~1 minute.
2. **Dry-Run Mode (`--dry-run`)**: Validates shell flags, environment resolution, and prints exact commands without executing compute or network calls.
3. **Full Mode (default)**: Executes full 50-evaluation exploration campaigns ($B=50$, full DEV profiling pools with 5% mini-batch early pruning, held-out TEST evaluation, 3 seeds) against live PostgreSQL 16 + `pgvector` + TriDB, vLLM, and AgentGym environment servers, with the experience store populated exclusively from TRAIN trajectories.

## 2. Expected Wall-Clock Runtimes

| Stage | `--smoke` (CPU) | Full Scale (2× RTX PRO 6000) |
| :--- | :--- | :--- |
| `scripts/prepare_data.sh` | < 5 s | ~25 min (download + embed + index) |
| `scripts/train_vae.sh` | ~5 s | ~35 min (1M plans, 15 epochs, $d=32$) |
| `scripts/exp1_memory_baselines.sh` | ~2 s | ~3–5 h (7 baselines × 3 benchmarks) |
| `scripts/exp2_plan_exploration.sh` | ~15 s | ~8.5–14.5 h per benchmark (COAT, $B=50$) |
| `scripts/exp3_dynamic_selection.sh` | ~10 s | ~5 min (offline OOF CV + replay, zero agent runs) |
| `scripts/exp4_ablations.sh` | ~20 s | ~25 h (all ScienceWorld ablation arms) |
| `scripts/exp5_transfer.sh` | ~10 s | ~6 h (all 6 directed benchmark pairs) |

## 3. Reproducibility Notes and Tolerances

- **Deterministic Decoding**: All agent rollouts use temperature $0.0$ (`top_p=1.0`), ensuring exact context materialization reuse is strictly lossless.
- **Data Isolation**: Each benchmark is split 70%/20%/10% into disjoint TRAIN, DEV, and TEST pools. The unified trajectory store is populated exclusively from the 70% TRAIN split. Offline Phase II plan exploration and Phase III predictor training / $\lambda^*$ calibration run exclusively on the 20% DEV split. Held-out 10% TEST tasks never enter the experience corpus, Phase II BO surrogates, or Phase III predictors/calibration.
- **Hardware Variance**: Absolute wall-clock latency ($L$) varies with GPU throughput and vLLM batching concurrency; relative speedups, token reductions, and quality rankings are stable across seeds.
- **SMAC3 Baseline**: Official `smac==2.4.1` and `ConfigSpace==1.2.2` are specified in `requirements-baselines.txt`. When running `scripts/smoke_test.sh` in environments without `smac`, `coat/optimizer/baselines.py` falls back to an equivalent scikit-learn Random Forest + ParEGO surrogate so CPU smoke testing remains self-contained.

## 4. Artifact Evaluation Checklist

- [x] Standalone repository with zero external local-path dependencies
- [x] All source files free of dead code, personal identifiers, and comments
- [x] Automated `scripts/smoke_test.sh` verifying syntax, imports, dry-runs, and full algorithmic execution of Phases I–III and Experiments 1–5
- [x] Declarative JSON configs under `configs/` and PostgreSQL 16 + TriDB schema under `sql/schema.sql`
- [x] Official download URLs for all benchmarks, trajectory corpora, models, and database extensions
