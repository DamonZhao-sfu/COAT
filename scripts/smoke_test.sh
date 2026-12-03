#!/usr/bin/env bash
set -euo pipefail

export COAT_NUM_THREADS="${COAT_NUM_THREADS:-2}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

echo "[1/5] Shell syntax check"
for sh_file in "${REPO_ROOT}"/scripts/*.sh; do
  bash -n "${sh_file}"
done

echo "[2/5] Python compile and import check"
"${PYTHON_BIN}" -m compileall -q "${REPO_ROOT}/coat"
"${PYTHON_BIN}" -c "
import coat
import coat.config
import coat.grammar.lang
import coat.grammar.sampler
import coat.vae.model
import coat.vae.train
import coat.optimizer.space
import coat.optimizer.structure_gp
import coat.optimizer.latent_gp
import coat.optimizer.acquisition
import coat.optimizer.pcn
import coat.optimizer.llm_proposer
import coat.optimizer.pruning
import coat.optimizer.engine
import coat.optimizer.baselines
import coat.router.pruning
import coat.router.predictors
import coat.router.calibration
import coat.router.stackrank
import coat.store.pg_store
import coat.store.rerankers
import coat.store.executor
import coat.store.evaluator
import coat.baselines.memory_systems
import coat.data.synthetic
import coat.data.prepare
print('All coat modules imported successfully.')
"

echo "[3/5] Dry-run check of setup, model download, and service scripts"
bash "${REPO_ROOT}/scripts/setup_env.sh" --dry-run
bash "${REPO_ROOT}/scripts/download_models.sh" --dry-run
bash "${REPO_ROOT}/scripts/prepare_data.sh" --dry-run
bash "${REPO_ROOT}/scripts/start_services.sh" --dry-run

echo "[4/5] End-to-end smoke execution of data prep, Phase I VAE, and Experiments 1-5"
SMOKE_OUT="${COAT_RESULTS_DIR}/smoke_run"
rm -rf "${SMOKE_OUT}"
COAT_RESULTS_DIR="${SMOKE_OUT}" bash "${REPO_ROOT}/scripts/run_all.sh" --smoke

echo "[5/5] Verifying generated smoke artifacts"
for f in \
  "${COAT_DATA_DIR}/smoke/manifest.json" \
  "${SMOKE_OUT}/phase1_vae/vae_d32_metrics.json" \
  "${SMOKE_OUT}/exp1_memory_baselines/memory_baselines_summary.json" \
  "${SMOKE_OUT}/exp2_plan_exploration/scienceworld/exploration_summary.json" \
  "${SMOKE_OUT}/exp3_dynamic_selection/scienceworld/dynamic_selection_report.json" \
  "${SMOKE_OUT}/exp4_ablations/scienceworld/ablations_summary.json" \
  "${SMOKE_OUT}/exp5_transfer/alfworld_to_scienceworld/transfer_summary.json"; do
  test -s "${f}" || { echo "Missing smoke artifact: ${f}" >&2; exit 1; }
done

echo "COAT VLDB artifact smoke test PASSED."
