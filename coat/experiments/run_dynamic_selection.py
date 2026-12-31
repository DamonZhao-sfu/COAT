from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_json_config, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.acquisition import Observation
from coat.optimizer.structure_gp import plan_features
from coat.router.calibration import (
    DEFAULT_LAMBDA_GRID,
    DynamicPlanRouter,
    calibrate_lambda,
    compute_reference_costs,
    offline_replay_sweep,
    select_table5_operating_point,
)
from coat.router.predictors import FAMILIES, SharedEnsemblePredictor
from coat.router.pruning import near_frontier_candidates, strict_front_3d


def main() -> None:
    defaults = load_json_config("coat_default.json").get("phase3_router", {})
    ap = argparse.ArgumentParser(
        description="Experiment 3: Query-Aware Dynamic Retrieval Plan Selection (Section 7.4 & Table 6)."
    )
    ap.add_argument(
        "--dataset",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--k-folds", type=int, default=int(defaults.get("k_folds", 5)))
    ap.add_argument("--eps-q", type=float, default=float(defaults.get("eps_q", 0.02)))
    ap.add_argument("--eps-c", type=float, default=float(defaults.get("eps_c", 0.25)))
    ap.add_argument("--w-t", type=float, default=float(defaults.get("w_t", 0.5)))
    ap.add_argument("--w-l", type=float, default=float(defaults.get("w_l", 0.5)))
    ap.add_argument("--exp2-dir", type=Path, default=None)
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
        n_train_smoke=75,
        n_dev_smoke=15,
        n_test_smoke=10,
        seed=args.seed,
    )
    n_dev = len(env.dev_ids)
    n_test = len(env.test_ids)

    # Paper Section 6: reuse Phase II DEV exploration logs with zero extra DEV rollouts.
    exp2_dir = args.exp2_dir or (
        rt.results_dir / "exp2_plan_exploration" / args.dataset
    )
    exp2_summary_p = exp2_dir / "exploration_summary.json"
    seed_receipts_p = exp2_dir / f"coat_dev_receipts_seed{args.seed}.json"
    exp2_receipts_p = (
        seed_receipts_p if seed_receipts_p.exists() else (exp2_dir / "coat_dev_receipts.json")
    )
    reused_phase2_logs = False

    observations: list[Observation] = []
    if exp2_summary_p.exists() and exp2_receipts_p.exists():
        exp2_summary = json.loads(exp2_summary_p.read_text(encoding="utf-8"))
        exp2_receipts = json.loads(exp2_receipts_p.read_text(encoding="utf-8"))
        coat_meta = exp2_summary.get("methods", {}).get("coat", {})
        by_seed = coat_meta.get("dev_observations_by_seed") or {}
        coat_obs_raw = by_seed.get(str(args.seed)) or coat_meta.get("dev_observations", [])
        complete_entries = [
            o
            for o in coat_obs_raw
            if o.get("complete")
            and o["key"] in exp2_receipts
            and all(tid in exp2_receipts[o["key"]] for tid in env.dev_ids)
        ]
        if len(complete_entries) >= 3:
            reused_phase2_logs = True
            obs_q = np.zeros((n_dev, len(complete_entries)), dtype=float)
            obs_t = np.zeros((n_dev, len(complete_entries)), dtype=float)
            obs_l = np.zeros((n_dev, len(complete_entries)), dtype=float)
            for ci, entry in enumerate(complete_entries):
                recs = exp2_receipts[entry["key"]]
                for qi, tid in enumerate(env.dev_ids):
                    obs_q[qi, ci] = float(recs[tid]["quality"])
                    obs_t[qi, ci] = float(recs[tid]["tokens"])
                    obs_l[qi, ci] = float(recs[tid]["latency_s"])
                observations.append(
                    Observation(
                        config=PC.canonical_config(entry["config"]),
                        q=float(obs_q[:, ci].mean()),
                        t=float(obs_t[:, ci].mean()),
                        l=float(obs_l[:, ci].mean()),
                        q_se=float(obs_q[:, ci].std(ddof=1) / np.sqrt(n_dev))
                        if n_dev > 1
                        else 0.0,
                        t_se=float(obs_t[:, ci].std(ddof=1) / np.sqrt(n_dev))
                        if n_dev > 1
                        else 0.0,
                        l_se=float(obs_l[:, ci].std(ddof=1) / np.sqrt(n_dev))
                        if n_dev > 1
                        else 0.0,
                    )
                )

    if not reused_phase2_logs:
        if args.mode == "full":
            raise FileNotFoundError(
                f"Missing Phase II exploration logs under {exp2_dir}. "
                "Run `bash scripts/exp2_plan_exploration.sh` first or pass `--exp2-dir`."
            )
        space = PC.SpaceV2()
        candidate_cfgs = space.sample(n_cands, seed=args.seed + 7)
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
                    t_se=float(obs_t[:, ci].std(ddof=1) / np.sqrt(n_dev))
                    if n_dev > 1
                    else 0.0,
                    l_se=float(obs_l[:, ci].std(ddof=1) / np.sqrt(n_dev))
                    if n_dev > 1
                    else 0.0,
                )
            )

    retained = near_frontier_candidates(
        observations, eps_q=args.eps_q, eps_c=args.eps_c
    )
    if not retained:
        raise RuntimeError("No near-frontier candidate plans retained for Phase III")
    ret_idx = [observations.index(r) for r in retained]
    ret_cfgs = [r.config for r in retained]
    p_feats = np.array([plan_features(PC.plan_of(c)) for c in ret_cfgs], dtype=float)
    q_embs_dev = np.array([env.task_embs[tid] for tid in env.dev_ids], dtype=float)
    q_embs_test = np.array([env.task_embs[tid] for tid in env.test_ids], dtype=float)

    y_dev = np.stack(
        [
            obs_q[:, ret_idx],
            np.log(np.maximum(obs_t[:, ret_idx], 1.0)),
            np.log(np.maximum(obs_l[:, ret_idx], 1e-3)),
        ],
        axis=-1,
    )

    predictor = SharedEnsemblePredictor(
        families=FAMILIES, k_folds=k_folds, seed=args.seed, fast=(args.mode == "smoke")
    )
    oof_pred = predictor.fit(p_feats, q_embs_dev, y_dev)
    ref_costs = compute_reference_costs(obs_t[:, ret_idx], obs_l[:, ret_idx])
    sweep = offline_replay_sweep(
        oof_pred,
        obs_q[:, ret_idx],
        obs_t[:, ret_idx],
        obs_l[:, ret_idx],
        ref_costs,
        DEFAULT_LAMBDA_GRID,
        w_t=args.w_t,
        w_l=args.w_l,
    )

    # Evaluate retained candidate plans on TEST tasks once with the same episode
    # concurrency as exp1/exp2 (1 in smoke, 16 in full):
    # 1) Provides true TEST-task predictor accuracy (Paper Table 6 & Section 7.4).
    # 2) Builds COAT (fixed) TEST frontier and COAT (dynamic) TEST frontier across lambda.
    from concurrent.futures import ThreadPoolExecutor

    test_q = np.zeros((n_test, len(ret_cfgs)), dtype=float)
    test_t = np.zeros((n_test, len(ret_cfgs)), dtype=float)
    test_l = np.zeros((n_test, len(ret_cfgs)), dtype=float)
    test_steps = np.zeros((n_test, len(ret_cfgs)), dtype=float)
    conc = 1 if args.mode == "smoke" else 16
    for ci, cfg in enumerate(ret_cfgs):
        if conc > 1 and n_test > 1:
            with ThreadPoolExecutor(max_workers=min(conc, n_test)) as pool:
                recs = list(pool.map(lambda tid: env.evaluate_task(cfg, tid), env.test_ids))
        else:
            recs = [env.evaluate_task(cfg, tid) for tid in env.test_ids]
        for qi, rec in enumerate(recs):
            test_q[qi, ci] = float(rec["quality"])
            test_t[qi, ci] = float(rec["tokens"])
            test_l[qi, ci] = float(rec["latency_s"])
            test_steps[qi, ci] = float(rec.get("steps", 0.0))

    y_test = np.stack(
        [
            test_q,
            np.log(np.maximum(test_t, 1.0)),
            np.log(np.maximum(test_l, 1e-3)),
        ],
        axis=-1,
    )
    test_predictor_accuracy = predictor.evaluate_on_grid(p_feats, q_embs_test, y_test)

    # Build static COAT (fixed) TEST frontier strictly from the DEV Pareto frontier F
    # (matching the exact candidate-pool rule used for all optimizer baselines in exp2).
    dev_q_all = np.array([o.q for o in observations], dtype=float)
    dev_t_all = np.array([o.t for o in observations], dtype=float)
    dev_l_all = np.array([o.l for o in observations], dtype=float)
    strict_dev_front_set = {int(i) for i in strict_front_3d(dev_q_all, dev_t_all, dev_l_all)}
    strict_ret_positions = [
        ci for ci, obs_idx in enumerate(ret_idx) if obs_idx in strict_dev_front_set
    ] or list(range(len(ret_cfgs)))

    fixed_test_pts = [
        {
            "key": PC.key_v2(ret_cfgs[ci]),
            "plan": PC.describe(ret_cfgs[ci]),
            "q": round(float(test_q[:, ci].mean()), 4),
            "t": round(float(test_t[:, ci].mean()), 1),
            "l": round(float(test_l[:, ci].mean()), 2),
        }
        for ci in strict_ret_positions
    ]
    fix_front_idx = strict_front_3d(
        np.array([p["q"] for p in fixed_test_pts]),
        np.array([p["t"] for p in fixed_test_pts]),
        np.array([p["l"] for p in fixed_test_pts]),
    )
    fixed_test_frontier = [fixed_test_pts[i] for i in fix_front_idx]
    coat_fixed_peak_test_q = round(
        max((float(p["q"]) for p in fixed_test_frontier), default=0.0), 4
    )

    # Build dynamic COAT (dyn.) TEST frontier across the lambda grid using predictors
    # trained exclusively on DEV over the near-frontier pool C (Section 6.2-6.3).
    dyn_test_pts = []
    dyn_test_by_lam: dict[float, dict] = {}
    q_idx_test = np.arange(n_test)
    for lam in DEFAULT_LAMBDA_GRID:
        router = DynamicPlanRouter(
            ret_cfgs, p_feats, predictor, ref_costs, lam, w_t=args.w_t, w_l=args.w_l
        )
        chosen = np.array(
            [router.select(q_embs_test[qi])[0] for qi in range(n_test)], dtype=int
        )
        pt = {
            "lambda": float(lam),
            "unique_plans_used": int(len(set(chosen.tolist()))),
            "q": round(float(np.mean(test_q[q_idx_test, chosen])), 4),
            "t": round(float(np.mean(test_t[q_idx_test, chosen])), 1),
            "l": round(float(np.mean(test_l[q_idx_test, chosen])), 2),
            "avg_steps": round(float(np.mean(test_steps[q_idx_test, chosen])), 2),
        }
        dyn_test_pts.append(pt)
        dyn_test_by_lam[float(lam)] = pt
    dyn_front_idx = strict_front_3d(
        np.array([p["q"] for p in dyn_test_pts]),
        np.array([p["t"] for p in dyn_test_pts]),
        np.array([p["l"] for p in dyn_test_pts]),
    )
    dyn_test_frontier = [dyn_test_pts[i] for i in dyn_front_idx]

    # Reuse exp2 shared_ref_costs from the resolved --exp2-dir when available so Eq. (8)
    # ranking matches exp2 identically (including custom exp6 backbone directories).
    table5_ref_costs = ref_costs
    if exp2_summary_p.exists():
        try:
            exp2_meta = json.loads(exp2_summary_p.read_text(encoding="utf-8"))
            if isinstance(exp2_meta.get("shared_ref_costs"), dict):
                table5_ref_costs = exp2_meta["shared_ref_costs"]
        except Exception:
            pass

    # Table 5 shared targets: 100%, 95%, and 90% of COAT (fixed) TEST peak quality (no fallback).
    strict_dev_peak_q = max(float(observations[i].q) for i in strict_dev_front_set) if strict_dev_front_set else float(max(o.q for o in retained))
    goals = {}
    for pct in (100, 95, 90):
        q_target = round(coat_fixed_peak_test_q * (pct / 100.0), 3)
        dyn_pick = select_table5_operating_point(
            dyn_test_frontier, q_target, table5_ref_costs, w_t=args.w_t, w_l=args.w_l
        )
        fix_pick = select_table5_operating_point(
            fixed_test_frontier, q_target, table5_ref_costs, w_t=args.w_t, w_l=args.w_l
        )
        cal_dev = calibrate_lambda(
            sweep,
            strict_dev_peak_q * (pct / 100.0),
            ref_costs=ref_costs,
            w_t=args.w_t,
            w_l=args.w_l,
        )
        goals[f"{pct}%"] = {
            "q_target": q_target,
            "target_anchor": "coat_fixed_test_peak",
            "dev_calibrated_lambda": cal_dev["lambda"] if cal_dev else None,
            "coat_dynamic_test": "n/a"
            if dyn_pick is None
            else {
                "q": dyn_pick["q"],
                "tokens_k": round(dyn_pick["t"] / 1000.0, 2),
                "latency_s": dyn_pick["l"],
                "avg_steps": dyn_pick["avg_steps"],
                "lambda": dyn_pick["lambda"],
                "unique_plans_used": dyn_pick["unique_plans_used"],
            },
            "coat_fixed_test": "n/a"
            if fix_pick is None
            else {
                "q": fix_pick["q"],
                "tokens_k": round(fix_pick["t"] / 1000.0, 2),
                "latency_s": fix_pick["l"],
            },
        }

    serving_ms = predictor.benchmark_serving_latency_ms(
        p_feats, q_embs_test[0], n_iters=20
    )
    report = {
        "dataset": args.dataset,
        "mode": args.mode,
        "split_sizes": env.split_sizes(),
        "reused_phase2_logs": reused_phase2_logs,
        "eps_q": args.eps_q,
        "eps_c": args.eps_c,
        "w_t": args.w_t,
        "w_l": args.w_l,
        "strict_dev_frontier_size": len(strict_dev_front_set),
        "retained_candidates": len(ret_cfgs),
        "coat_fixed_peak_test_q": coat_fixed_peak_test_q,
        "ref_costs": ref_costs,
        "table5_ref_costs": table5_ref_costs,
        "serving_latency_ms": round(serving_ms, 3),
        "predictor_accuracy": test_predictor_accuracy,
        "predictor_accuracy_dev_oof": predictor.family_metrics,
        "fixed_test_frontier": fixed_test_frontier,
        "dyn_test_frontier": dyn_test_frontier,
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
