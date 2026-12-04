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

echo "[5/5] Verifying generated smoke artifacts and TRAIN/DEV/TEST split isolation"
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

"${PYTHON_BIN}" - "${COAT_DATA_DIR}" "${SMOKE_OUT}" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
from coat.data.prepare import split_train_dev_test
from coat.data.synthetic import SmokeBenchmarkEnv

data_dir = Path(sys.argv[1])
smoke_out = Path(sys.argv[2])

for total, exp_tr, exp_dev, exp_te in (
    (3992, 2794, 798, 400),
    (2276, 1593, 455, 228),
    (4130, 2891, 826, 413),
):
    tr, dv, te = split_train_dev_test([{"id": i} for i in range(total)], seed=0)
    assert (len(tr), len(dv), len(te)) == (exp_tr, exp_dev, exp_te)

for ds in ("alfworld", "scienceworld", "webshop"):
    sp = json.loads((data_dir / "smoke" / ds / "splits.json").read_text())
    tr, dv, te = set(sp["train_ids"]), set(sp["dev_ids"]), set(sp["test_ids"])
    assert len(tr) == 70 and len(dv) == 20 and len(te) == 10
    assert not (tr & dv) and not (tr & te) and not (dv & te)
    emb = np.load(data_dir / "smoke" / ds / "embeddings.npz")
    assert len(emb["train"]) == 70 and len(emb["dev"]) == 20 and len(emb["test"]) == 10
    env = SmokeBenchmarkEnv(ds, seed=0)
    assert env.store_task_ids == set(env.train_ids)
    assert not (env.store_task_ids & set(env.dev_ids))
    assert not (env.store_task_ids & set(env.test_ids))

exp2 = json.loads((smoke_out / "exp2_plan_exploration" / "scienceworld" / "exploration_summary.json").read_text())
assert exp2["split_sizes"] == {"train": 70, "dev": 20, "test": 10}
assert "dev_observations" in exp2["methods"]["coat"]
assert "train_observations" not in exp2["methods"]["coat"]
assert "matched_quality_test" in exp2

exp3 = json.loads((smoke_out / "exp3_dynamic_selection" / "scienceworld" / "dynamic_selection_report.json").read_text())
assert exp3["split_sizes"] == {"train": 70, "dev": 20, "test": 10}

exp4 = json.loads((smoke_out / "exp4_ablations" / "scienceworld" / "ablations_summary.json").read_text())
assert exp4["split_sizes"] == {"train": 70, "dev": 20, "test": 10}
assert "test_pareto_tokens" in exp4["ablation_arms"]["joint_coat"]

exp5 = json.loads((smoke_out / "exp5_transfer" / "alfworld_to_scienceworld" / "transfer_summary.json").read_text())
assert exp5["source_splits"] == {"train": 56, "dev": 16, "test": 8}
assert exp5["target_splits"] == {"train": 56, "dev": 16, "test": 8}
assert "transfer_plus_test_nhv" in exp5 and "from_scratch_test_nhv" in exp5
print("TRAIN/DEV/TEST split and isolation checks PASSED.")
PY

echo "COAT VLDB artifact smoke test PASSED."
