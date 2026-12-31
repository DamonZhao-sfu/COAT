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
import inspect
import json
import sys
from pathlib import Path
import numpy as np
from coat.data.prepare import split_train_dev_test
from coat.data.synthetic import SmokeBenchmarkEnv
from coat.optimizer import baselines as OB
from coat.optimizer.engine import evaluate_plan_with_pruning
from coat.optimizer.pruning import MaterializationCache

data_dir = Path(sys.argv[1])
smoke_out = Path(sys.argv[2])

for ds, total, exp_tr, exp_dev, exp_te in (
    ("alfworld", 3992, 2992, 600, 400),
    ("scienceworld", 2276, 1707, 341, 228),
    ("webshop", 4130, 3097, 620, 413),
):
    tr, dv, te = split_train_dev_test([{"id": i} for i in range(total)], seed=0, dataset=ds)
    assert (len(tr), len(dv), len(te)) == (exp_tr, exp_dev, exp_te), (ds, len(tr), len(dv), len(te))

for ds in ("alfworld", "scienceworld", "webshop"):
    sp = json.loads((data_dir / "smoke" / ds / "splits.json").read_text())
    tr, dv, te = set(sp["train_ids"]), set(sp["dev_ids"]), set(sp["test_ids"])
    assert len(tr) == 75 and len(dv) == 15 and len(te) == 10
    assert not (tr & dv) and not (tr & te) and not (dv & te)
    emb = np.load(data_dir / "smoke" / ds / "embeddings.npz")
    assert len(emb["train"]) == 75 and len(emb["dev"]) == 15 and len(emb["test"]) == 10
    env = SmokeBenchmarkEnv(ds, seed=0)
    assert env.store_task_ids == set(env.train_ids)
    assert not (env.store_task_ids & set(env.dev_ids))
    assert not (env.store_task_ids & set(env.test_ids))

# Verify Exp1 standalone memory baselines (ExpeL offline insights + success filter, A-MEM full steps, G-Memory 3-tier + LLM rerank, ExpHarness PPR + dynamic policy)
exp1 = json.loads((smoke_out / "exp1_memory_baselines" / "memory_baselines_summary.json").read_text())
assert exp1.get("mode") == "smoke"
for ds in ("alfworld", "scienceworld", "webshop"):
    assert exp1["benchmarks"][ds]["ExpHarness"].get("dynamic_policy") is True
from coat.baselines.memory_systems import AMEMBaseline, ExpeLBaseline, GMemoryBaseline
from coat.grammar import lang as GL
from coat.optimizer.structure_gp import plan_features
_env_chk = SmokeBenchmarkEnv("scienceworld", seed=0)
_expel = ExpeLBaseline()
_expel.fit(_env_chk.store, "scienceworld", mode="smoke")
assert len(_expel.insights) >= 3
_expel_ret = _expel.retrieve(_env_chk.store, "scienceworld", _env_chk.task_texts[_env_chk.test_ids[0]], _env_chk.task_embs[_env_chk.test_ids[0]], mode="smoke")
assert _expel_ret["retrieval_tokens"] == 0.0
assert _expel_ret["baseline_meta"]["all_retrieved_success"] is True
assert "[Successful Trajectory 1]" in _expel_ret["context"]
_amem = AMEMBaseline()
_amem.fit(_env_chk.store, "scienceworld", mode="smoke")
_amem_ret = _amem.retrieve(_env_chk.store, "scienceworld", _env_chk.task_texts[_env_chk.test_ids[0]], _env_chk.task_embs[_env_chk.test_ids[0]], mode="smoke")
assert "Step 1: Action:" in _amem_ret["context"]
_gmem = GMemoryBaseline()
_gmem.fit(_env_chk.store, "scienceworld", mode="smoke")
_gmem_ret = _gmem.retrieve(_env_chk.store, "scienceworld", _env_chk.task_texts[_env_chk.test_ids[0]], _env_chk.task_embs[_env_chk.test_ids[0]], mode="smoke")
assert _gmem_ret["retrieval_tokens"] > 0.0
assert _gmem_ret["baseline_meta"]["k"] == 10 and _gmem_ret["baseline_meta"]["hop"] == 2
assert "## Your Own Past Successes" in _gmem_ret["context"]
# Verify structure_gp distinguishes FILTER(outcome)->GRAPH->FILTER(llm) from FILTER(llm)->GRAPH->FILTER(outcome)
from coat.optimizer import space as PC_chk
_p1 = PC_chk.plan_of({PC_chk.PLAN_FIELD: "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk FILTER filter:outcome outcome:success GRAPH graph:bfs depth=1 fanout=3 dir:forward FILTER filter:llm tau=0.6 cover=8 view:summary INJECT inject:topk k=5 <eos>"})
_p2 = PC_chk.plan_of({PC_chk.PLAN_FIELD: "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk FILTER filter:llm tau=0.6 cover=8 view:summary GRAPH graph:bfs depth=1 fanout=3 dir:forward FILTER filter:outcome outcome:success INJECT inject:topk k=5 <eos>"})
assert plan_features(_p1) != plan_features(_p2), "structure_gp must distinguish relational vs LLM filter ordering around GRAPH"

# Verify Exp2 splits, shared-bounds NHV, shared COAT (fixed) TEST-peak targets (no fallback), and Phase II receipt export
exp2 = json.loads((smoke_out / "exp2_plan_exploration" / "scienceworld" / "exploration_summary.json").read_text())
assert exp2["split_sizes"] == {"train": 75, "dev": 15, "test": 10}
assert "dev_observations" in exp2["methods"]["coat"]
assert "rag_pe" in exp2["methods"]
assert "train_observations" not in exp2["methods"]["coat"]
assert "matched_quality_test" in exp2
assert all(g.get("target_anchor") == "coat_fixed_test_peak" for g in exp2["matched_quality_test"].values())
assert exp2.get("nhv_bounds") is not None
assert "coat_fixed_peak_test_q" in exp2
assert (smoke_out / "exp2_plan_exploration" / "scienceworld" / "coat_dev_receipts.json").is_file()
for m, mdata in exp2["methods"].items():
    vals = [pt["nhv"] for pt in mdata["nhv_curve"]]
    assert vals == sorted(vals), f"non-monotonic NHV curve for {m}: {vals}"
    assert vals[-1] == mdata["final_nhv"], f"final NHV mismatch for {m}"

# Verify real scrambled QMC Sobol sequence is used in run_sobol_baseline
sobol_src = inspect.getsource(OB.run_sobol_baseline)
assert "Sobol(" in sobol_src and "random_base2" in sobol_src and "random.Random" not in sobol_src

# Verify MaterializationCache genuinely skips run_agent_fn on cache hits
from coat.optimizer import space as PC
p1, p2 = PC.SpaceV2().sample(2, seed=0)
cache = MaterializationCache()
agent_calls = []
def _prep(cfg, tid):
    return {"context": f"same_ctx_{tid}", "retrieval_tokens": 12.0, "retrieval_latency_s": 0.05}
def _agent(cfg, tid, prep):
    agent_calls.append(tid)
    return {"quality": 0.9, "tokens": 100.0, "latency_s": 1.0, "context": prep["context"]}
evaluate_plan_with_pruning(
    p1, ["t1", "t2"], lambda c, t: _agent(c, t, _prep(c, t)), [], cache,
    use_reuse=True, use_early_pruning=False, mini_batch_frac=1.0, channel="test",
    prepare_context_fn=_prep, run_agent_fn=_agent,
)
assert len(agent_calls) == 2
obs2, _, _ = evaluate_plan_with_pruning(
    p2, ["t1", "t2"], lambda c, t: _agent(c, t, _prep(c, t)), [], cache,
    use_reuse=True, use_early_pruning=False, mini_batch_frac=1.0, channel="test",
    prepare_context_fn=_prep, run_agent_fn=_agent,
)
assert len(agent_calls) == 2, f"Cache hit failed to skip run_agent_fn: {agent_calls}"
assert obs2.reused_tasks == 2 and cache.hits == 2

# Verify Exp3 reuses Phase II DEV receipts with zero extra DEV profiling & reports TEST predictor accuracy
exp3 = json.loads((smoke_out / "exp3_dynamic_selection" / "scienceworld" / "dynamic_selection_report.json").read_text())
assert exp3["split_sizes"] == {"train": 75, "dev": 15, "test": 10}
assert exp3.get("reused_phase2_logs") is True
assert "ref_costs" in exp3 and "T_ref" in exp3["ref_costs"] and "L_ref" in exp3["ref_costs"]
assert all(g.get("target_anchor") == "coat_fixed_test_peak" for g in exp3["goals"].values())
assert "ensemble" in exp3["predictor_accuracy"]

# Verify Exp4 ablations (including w/o VAE discrete local mutation, separate pruning arms, and d=16 smoke default)
exp4 = json.loads((smoke_out / "exp4_ablations" / "scienceworld" / "ablations_summary.json").read_text())
assert exp4["split_sizes"] == {"train": 75, "dev": 15, "test": 10}
assert exp4.get("vae_default_dim") == 16
assert "test_pareto_tokens" in exp4["ablation_arms"]["joint_coat"]
assert "wo_vae_discrete" in exp4["ablation_arms"]
assert "wo_materialization_reuse" in exp4["ablation_arms"]
assert "wo_early_pruning" in exp4["ablation_arms"]
assert exp4.get("nhv_bounds") is not None
for arm, adata in exp4["ablation_arms"].items():
    vals = [pt["nhv"] for pt in adata["nhv_curve"]]
    assert vals == sorted(vals), f"non-monotonic NHV curve for {arm}: {vals}"
    assert vals[-1] == adata["final_nhv"], f"final NHV mismatch for {arm}"

# Verify Exp5 transfer splits (75/15/10 -> 60/12/8 in smoke)
exp5 = json.loads((smoke_out / "exp5_transfer" / "alfworld_to_scienceworld" / "transfer_summary.json").read_text())
assert exp5["source_splits"] == {"train": 60, "dev": 12, "test": 8}
assert exp5["target_splits"] == {"train": 60, "dev": 12, "test": 8}
assert "transfer_plus_test_nhv" in exp5 and "from_scratch_test_nhv" in exp5
assert exp5.get("dev_nhv_bounds") is not None and exp5.get("test_nhv_bounds") is not None
print("TRAIN/DEV/TEST split, isolation, pre-rollout reuse, Sobol QMC, Phase III reuse, and NHV checks PASSED.")
PY

echo "COAT VLDB artifact smoke test PASSED."
