from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.acquisition import Observation
from coat.optimizer.structure_gp import plan_features
from coat.router.calibration import (
    DEFAULT_LAMBDA_GRID,
    DynamicPlanRouter,
    calibrate_lambda,
    compute_utility_scales,
    offline_replay_sweep,
)
from coat.router.predictors import FAMILIES, SharedEnsemblePredictor
from coat.router.pruning import near_frontier_candidates


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 3: Query-Aware Dynamic Retrieval Plan Selection (Section 7.4)."
    )
    ap.add_argument(
        "--dataset",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--k-folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_threads()
    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp3_dynamic_selection" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cands = 8 if args.mode == "smoke" else 14
    k_folds = 3 if args.mode == "smoke" else args.k_folds

    env = load_benchmark_runtime(
        args.dataset,
        args.mode,
        rt,
        n_train_smoke=70,
        n_dev_smoke=20,
        n_test_smoke=10,
        seed=args.seed,
    )
    n_dev = len(env.dev_ids)
    space = PC.SpaceV2()
    candidate_cfgs = space.sample(n_cands, seed=args.seed + 7)

    observations = []
    obs_q = np.zeros((n_dev, len(candidate_cfgs)), dtype=float)
    obs_t = np.zeros((n_dev, len(candidate_cfgs)), dtype=float)
    obs_l = np.zeros((n_dev, len(candidate_cfgs)), dtype=float)

    for ci, cfg in enumerate(candidate_cfgs):
        for qi, tid in enumerate(env.dev_ids):
            rec = env.evaluate_task(cfg, tid)
            obs_q[qi, ci] = rec["quality"]
            obs_t[qi, ci] = rec["tokens"]
            obs_l[qi, ci] = rec["latency_s"]
        observations.append(
            Observation(
                config=cfg,
                q=float(obs_q[:, ci].mean()),
                t=float(obs_t[:, ci].mean()),
                l=float(obs_l[:, ci].mean()),
                q_se=float(obs_q[:, ci].std(ddof=1) / np.sqrt(n_dev))
                if n_dev > 1
                else 0.0,
                t_se=float(np.log(obs_t[:, ci]).std(ddof=1) / np.sqrt(n_dev))
                if n_dev > 1
                else 0.0,
                l_se=float(np.log(obs_l[:, ci]).std(ddof=1) / np.sqrt(n_dev))
                if n_dev > 1
                else 0.0,
            )
        )

    retained = near_frontier_candidates(observations, tau_q=0.05, tau_c=0.25)
    if len(retained) < 3:
        retained = observations[: max(3, min(6, len(observations)))]
    ret_idx = [observations.index(r) for r in retained]
    ret_cfgs = [r.config for r in retained]
    p_feats = np.array([plan_features(PC.plan_of(c)) for c in ret_cfgs], dtype=float)
    q_embs_dev = np.array([env.task_embs[tid] for tid in env.dev_ids], dtype=float)
    q_embs_test = np.array([env.task_embs[tid] for tid in env.test_ids], dtype=float)

    y_dev = np.stack(
        [obs_q[:, ret_idx], np.log(obs_t[:, ret_idx]), np.log(obs_l[:, ret_idx])],
        axis=-1,
    )
    cand_se = np.array([[r.q_se, r.t_se, r.l_se] for r in retained], dtype=float)

    predictor = SharedEnsemblePredictor(
        families=FAMILIES, k_folds=k_folds, seed=args.seed, fast=(args.mode == "smoke")
    )
    oof_pred = predictor.fit(p_feats, q_embs_dev, y_dev, env.dev_ids)
    scales = compute_utility_scales(oof_pred, cand_se)
    sweep = offline_replay_sweep(
        oof_pred,
        obs_q[:, ret_idx],
        obs_t[:, ret_idx],
        obs_l[:, ret_idx],
        scales,
        DEFAULT_LAMBDA_GRID,
    )

    peak_dev_q = float(np.max(obs_q[:, ret_idx].mean(axis=0)))
    goals = {}
    for pct in (100, 95, 90):
        q_target = peak_dev_q * (pct / 100.0)
        cal = calibrate_lambda(sweep, q_target)
        router = DynamicPlanRouter(ret_cfgs, p_feats, predictor, scales, cal["lambda"])

        dyn_recs = []
        used_plans = set()
        for qi, tid in enumerate(env.test_ids):
            c_idx, chosen_cfg, _ = router.select(q_embs_test[qi])
            used_plans.add(c_idx)
            dyn_recs.append(env.evaluate_task(chosen_cfg, tid))

        fixed_feas = [r for r in retained if r.q >= q_target - 1e-12] or [
            max(retained, key=lambda r: r.q)
        ]
        fixed_pick = min(fixed_feas, key=lambda r: r.t + r.l * 1000.0)
        fix_recs = [env.evaluate_task(fixed_pick.config, tid) for tid in env.test_ids]

        goals[f"{pct}%"] = {
            "q_target": round(q_target, 4),
            "lambda_star": cal["lambda"],
            "unique_plans_used": len(used_plans),
            "coat_dynamic_test": {
                "q": round(float(np.mean([r["quality"] for r in dyn_recs])), 4),
                "tokens_k": round(
                    float(np.mean([r["tokens"] for r in dyn_recs]) / 1000.0), 2
                ),
                "latency_s": round(
                    float(np.mean([r["latency_s"] for r in dyn_recs])), 2
                ),
            },
            "coat_fixed_test": {
                "q": round(float(np.mean([r["quality"] for r in fix_recs])), 4),
                "tokens_k": round(
                    float(np.mean([r["tokens"] for r in fix_recs]) / 1000.0), 2
                ),
                "latency_s": round(
                    float(np.mean([r["latency_s"] for r in fix_recs])), 2
                ),
            },
        }

    serving_ms = predictor.benchmark_serving_latency_ms(
        p_feats, q_embs_test[0], n_iters=20
    )
    report = {
        "dataset": args.dataset,
        "split_sizes": env.split_sizes(),
        "retained_candidates": len(ret_cfgs),
        "scales": scales,
        "serving_latency_ms": round(serving_ms, 3),
        "predictor_accuracy": predictor.family_metrics,
        "goals": goals,
    }
    out_file = out_dir / "dynamic_selection_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(out_file),
                "serving_ms": report["serving_latency_ms"],
                "goals": list(goals.keys()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
