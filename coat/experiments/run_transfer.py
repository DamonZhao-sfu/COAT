from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime, resolve_vae_checkpoint
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    Observation,
    compute_nhv_bounds,
    format_nhv_bounds,
    normalized_hv,
)
from coat.optimizer.engine import (
    ExplorationConfig,
    evaluate_plan_with_pruning,
    run_coat_exploration,
)
from coat.optimizer.structure_gp import plan_features
from coat.router.calibration import (
    DEFAULT_LAMBDA_GRID,
    DynamicPlanRouter,
    calibrate_lambda,
    compute_reference_costs,
    offline_replay_sweep,
)
from coat.router.predictors import FAMILIES, SharedEnsemblePredictor
from coat.router.pruning import near_frontier_candidates, strict_front_3d


def _extract_pareto_configs(observations) -> list[dict]:
    comp = [o for o in observations if o.complete] or list(observations)
    q = np.array([o.q for o in comp], dtype=float)
    t = np.array([o.t for o in comp], dtype=float)
    l = np.array([o.l for o in comp], dtype=float)
    idx = strict_front_3d(q, t, l)
    return [comp[i].config for i in idx]


def _fit_dynamic_router(
    observations,
    receipts: dict[str, dict[str, dict]],
    dev_ids: list[str],
    task_embs: dict[str, np.ndarray],
    *,
    k_folds: int,
    seed: int,
    fast: bool,
) -> DynamicPlanRouter | None:
    complete = [
        o
        for o in observations
        if o.complete
        and PC.key_v2(o.config) in receipts
        and all(tid in receipts[PC.key_v2(o.config)] for tid in dev_ids)
    ]
    if len(complete) < 2 or len(dev_ids) < 3:
        return None
    retained = near_frontier_candidates(complete, eps_q=0.02, eps_c=0.25) or complete
    cfgs = [r.config for r in retained]
    n_q, n_c = len(dev_ids), len(cfgs)
    obs_q = np.zeros((n_q, n_c), dtype=float)
    obs_t = np.zeros((n_q, n_c), dtype=float)
    obs_l = np.zeros((n_q, n_c), dtype=float)
    for ci, cfg in enumerate(cfgs):
        recs = receipts[PC.key_v2(cfg)]
        for qi, tid in enumerate(dev_ids):
            obs_q[qi, ci] = float(recs[tid]["quality"])
            obs_t[qi, ci] = float(recs[tid]["tokens"])
            obs_l[qi, ci] = float(recs[tid]["latency_s"])
    p_feats = np.array([plan_features(PC.plan_of(c)) for c in cfgs], dtype=float)
    q_embs = np.array([task_embs[tid] for tid in dev_ids], dtype=float)
    y_dev = np.stack(
        [
            obs_q,
            np.log(np.maximum(obs_t, 1.0)),
            np.log(np.maximum(obs_l, 1e-3)),
        ],
        axis=-1,
    )
    pred = SharedEnsemblePredictor(
        families=FAMILIES, k_folds=min(k_folds, n_q), seed=seed, fast=fast
    )
    oof = pred.fit(p_feats, q_embs, y_dev)
    ref_costs = compute_reference_costs(obs_t, obs_l)
    sweep = offline_replay_sweep(oof, obs_q, obs_t, obs_l, ref_costs, DEFAULT_LAMBDA_GRID)
    cal = calibrate_lambda(sweep, float(max(r.q for r in retained)), ref_costs=ref_costs)
    return DynamicPlanRouter(cfgs, p_feats, pred, ref_costs, cal["lambda"])


def _eval_router_on_test(
    router: DynamicPlanRouter | None, env, *, concurrent_episodes: int = 1
) -> dict | None:
    from concurrent.futures import ThreadPoolExecutor

    if router is None:
        return None
    selections = [router.select(env.task_embs[tid]) for tid in env.test_ids]
    used = {idx for idx, _, _ in selections}
    pairs = [(cfg, tid) for (_, cfg, _), tid in zip(selections, env.test_ids)]
    if concurrent_episodes > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=min(concurrent_episodes, len(pairs))) as pool:
            recs = list(pool.map(lambda p: env.evaluate_task(p[0], p[1]), pairs))
    else:
        recs = [env.evaluate_task(cfg, tid) for cfg, tid in pairs]
    return {
        "q": round(float(np.mean([r["quality"] for r in recs])), 4),
        "tokens_k": round(float(np.mean([r["tokens"] for r in recs]) / 1000.0), 2),
        "latency_s": round(float(np.mean([r["latency_s"] for r in recs])), 2),
        "unique_plans_used": len(used),
    }


def _load_target_50eval_test_obs(exp2_dir: Path | None) -> list[Observation]:
    if exp2_dir is None:
        return []
    sp = exp2_dir / "exploration_summary.json"
    if not sp.exists():
        return []
    data = json.loads(sp.read_text(encoding="utf-8"))
    coat = data.get("methods", {}).get("coat", {})
    pts = coat.get("test_frontier_3d") or coat.get("test_pareto_tokens") or []
    out = []
    for pt in pts:
        out.append(
            Observation(
                config=PC.SpaceV2.default(),
                q=float(pt["q"]),
                t=float(pt["t"]),
                l=float(pt["l"]),
                q_se=0.0,
                t_se=0.0,
                l_se=0.0,
                complete=True,
                channel="coat_50eval",
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 5: Cross-Dataset Transfer (Section 7.6 & Fig. 13)."
    )
    ap.add_argument(
        "--source", choices=("alfworld", "scienceworld", "webshop"), default="alfworld"
    )
    ap.add_argument(
        "--target",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument("--extra-evals", type=int, default=20)
    ap.add_argument("--vae-ckpt", type=Path, default=None)
    ap.add_argument("--target-exp2-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_threads()
    rt = load_runtime_config()
    out_dir = args.out or (
        rt.results_dir / "exp5_transfer" / f"{args.source}_to_{args.target}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    src_budget = 6 if args.mode == "smoke" else 50
    extra_evals = 4 if args.mode == "smoke" else args.extra_evals
    scratch_budget = 6 if args.mode == "smoke" else args.extra_evals

    src_env = load_benchmark_runtime(
        args.source,
        args.mode,
        rt,
        n_train_smoke=60,
        n_dev_smoke=12,
        n_test_smoke=8,
        seed=args.seed,
    )
    tgt_env = load_benchmark_runtime(
        args.target,
        args.mode,
        rt,
        n_train_smoke=60,
        n_dev_smoke=12,
        n_test_smoke=8,
        seed=args.seed + 1,
    )

    ckpt_path = resolve_vae_checkpoint(
        args.vae_ckpt,
        rt.results_dir,
        args.mode,
        fallback_dir=out_dir,
        target_dim=32,
        seed=args.seed,
    )
    codec = PC.load_codec(ckpt_path, device="cpu")

    common_kw = dict(
        n_sobol_init=2 if args.mode == "smoke" else 5,
        n_seed_init=2 if args.mode == "smoke" else 3,
        n_llm_init=1 if args.mode == "smoke" else 2,
        n_global_pool=12 if args.mode == "smoke" else 1024,
        pcn_chains=4 if args.mode == "smoke" else 6,
        pcn_steps=4 if args.mode == "smoke" else 16,
        mc_samples=8 if args.mode == "smoke" else 32,
        offline_proposer=(args.mode == "smoke"),
        proposer_url=rt.proposer_url,
        proposer_api_key=rt.proposer_api_key,
        proposer_model=rt.proposer_model,
        seed=args.seed,
        mini_batch_frac=0.25 if args.mode == "smoke" else 0.05,
        concurrent_episodes=1 if args.mode == "smoke" else 16,
    )

    src_res = run_coat_exploration(
        codec,
        src_env.dev_ids,
        src_env.evaluate_task,
        ExplorationConfig(dataset=args.source, budget=src_budget, **common_kw),
        prepare_context_fn=src_env.prepare_context,
        run_agent_fn=src_env.run_agent,
    )
    src_front = _extract_pareto_configs(src_res["observations"])

    def _eval_configs_on_test(configs: list[dict], tag: str):
        obs_list = []
        for cfg in configs:
            obs, _, _ = evaluate_plan_with_pruning(
                cfg,
                tgt_env.test_ids,
                tgt_env.evaluate_task,
                [],
                None,
                use_reuse=False,
                use_early_pruning=False,
                mini_batch_frac=1.0,
                channel=tag,
                concurrent_episodes=common_kw["concurrent_episodes"],
            )
            obs_list.append(obs)
        return obs_list

    zero_shot_obs = _eval_configs_on_test(src_front, "zero_shot")
    k_folds = 3 if args.mode == "smoke" else 5
    src_router = _fit_dynamic_router(
        src_res["observations"],
        src_res["receipts"],
        src_env.dev_ids,
        src_env.task_embs,
        k_folds=k_folds,
        seed=args.seed,
        fast=(args.mode == "smoke"),
    )
    zero_shot_dynamic_test = _eval_router_on_test(
        src_router, tgt_env, concurrent_episodes=common_kw["concurrent_episodes"]
    )

    # Paper Section 7.6: Transfer+20 reuses source frontier plans, runs `extra_evals` (20)
    # additional retrieval plan explorations on target DEV, and recalibrates the selector.
    transfer_budget = len(src_front) + extra_evals
    transfer_plus = run_coat_exploration(
        codec,
        tgt_env.dev_ids,
        tgt_env.evaluate_task,
        ExplorationConfig(
            dataset=args.target,
            budget=transfer_budget,
            warm_start_configs=src_front,
            **common_kw,
        ),
        prepare_context_fn=tgt_env.prepare_context,
        run_agent_fn=tgt_env.run_agent,
    )
    transfer_plus_front = _extract_pareto_configs(transfer_plus["observations"])
    transfer_plus_test_obs = _eval_configs_on_test(
        transfer_plus_front, "transfer_plus_test"
    )
    transfer_plus_router = _fit_dynamic_router(
        transfer_plus["observations"],
        transfer_plus["receipts"],
        tgt_env.dev_ids,
        tgt_env.task_embs,
        k_folds=k_folds,
        seed=args.seed,
        fast=(args.mode == "smoke"),
    )
    transfer_plus_dynamic_test = _eval_router_on_test(
        transfer_plus_router, tgt_env, concurrent_episodes=common_kw["concurrent_episodes"]
    )

    scratch = run_coat_exploration(
        codec,
        tgt_env.dev_ids,
        tgt_env.evaluate_task,
        ExplorationConfig(
            dataset=args.target, budget=scratch_budget, **common_kw
        ),
        prepare_context_fn=tgt_env.prepare_context,
        run_agent_fn=tgt_env.run_agent,
    )
    scratch_front = _extract_pareto_configs(scratch["observations"])
    scratch_test_obs = _eval_configs_on_test(scratch_front, "from_scratch_test")

    # Include target benchmark's 50-eval COAT TEST frontier when available for shared NHV & % C50
    tgt_exp2_dir = args.target_exp2_dir or (
        rt.results_dir / "exp2_plan_exploration" / args.target
    )
    coat_50_test_obs = _load_target_50eval_test_obs(tgt_exp2_dir)

    dev_bounds = compute_nhv_bounds(
        [transfer_plus["observations"], scratch["observations"]]
    )
    test_groups = [zero_shot_obs, transfer_plus_test_obs, scratch_test_obs]
    if coat_50_test_obs:
        test_groups.append(coat_50_test_obs)
    test_bounds = compute_nhv_bounds(test_groups)

    zs_nhv = normalized_hv(zero_shot_obs, bounds=test_bounds)
    tp_nhv = normalized_hv(transfer_plus_test_obs, bounds=test_bounds)
    sc_nhv = normalized_hv(scratch_test_obs, bounds=test_bounds)
    c50_nhv = (
        normalized_hv(coat_50_test_obs, bounds=test_bounds) if coat_50_test_obs else None
    )

    report = {
        "mode": args.mode,
        "source": args.source,
        "target": args.target,
        "source_splits": src_env.split_sizes(),
        "target_splits": tgt_env.split_sizes(),
        "transferred_plans": len(src_front),
        "extra_evals": extra_evals,
        "transfer_total_evals": transfer_budget,
        "from_scratch_evals": scratch_budget,
        "dev_nhv_bounds": format_nhv_bounds(dev_bounds),
        "test_nhv_bounds": format_nhv_bounds(test_bounds),
        "zero_shot_test_nhv": round(zs_nhv, 4),
        "zero_shot_dynamic_test": zero_shot_dynamic_test,
        "transfer_plus_dev_nhv": round(
            normalized_hv(transfer_plus["observations"], bounds=dev_bounds), 4
        ),
        "transfer_plus_test_nhv": round(tp_nhv, 4),
        "transfer_plus_dynamic_test": transfer_plus_dynamic_test,
        "from_scratch_dev_nhv": round(
            normalized_hv(scratch["observations"], bounds=dev_bounds), 4
        ),
        "from_scratch_test_nhv": round(sc_nhv, 4),
        "coat_50_test_nhv": round(c50_nhv, 4) if c50_nhv is not None else None,
        "transfer_plus_pct_c50": round(tp_nhv / c50_nhv * 100.0, 1)
        if c50_nhv and c50_nhv > 0
        else None,
        "zero_shot_pct_c50": round(zs_nhv / c50_nhv * 100.0, 1)
        if c50_nhv and c50_nhv > 0
        else None,
    }
    out_file = out_dir / "transfer_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
