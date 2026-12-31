from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    ObjectiveSpec,
    compute_nhv_bounds,
    format_nhv_bounds,
    normalized_hv,
    recompute_nhv_curve,
)
from coat.optimizer.baselines import (
    run_llm_decoder_baseline,
    run_wo_vae_discrete_baseline,
)
from coat.optimizer.engine import ExplorationConfig, run_coat_exploration
from coat.optimizer.latent_gp import fit_latent_gp
from coat.optimizer.pruning import stage1_pruning_funnel
from coat.optimizer.structure_gp import FeatureCodec, fit_structure_gp, plan_features
from coat.router.calibration import (
    DEFAULT_LAMBDA_GRID,
    DynamicPlanRouter,
    calibrate_lambda,
    compute_reference_costs,
    offline_replay_sweep,
)
from coat.router.predictors import (
    FAMILIES,
    SharedEnsemblePredictor,
    evaluate_predictions,
)
from coat.router.pruning import near_frontier_candidates, strict_front_3d
from coat.vae.model import load_checkpoint
from coat.vae.train import train_plan_vae


def _pareto_2d(rows: list[dict], cost_key: str) -> list[dict]:
    front = []
    best_q = -1e9
    for r in sorted(rows, key=lambda x: (x[cost_key], -x["q"])):
        if r["q"] > best_q + 1e-9:
            front.append(r)
            best_q = r["q"]
    return front


def _evaluate_dev_frontier_on_test(
    observations,
    receipts,
    env,
    *,
    k_folds: int,
    seed: int,
    fast: bool,
    concurrent_episodes: int = 1,
) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    def _eval_batch(pairs: list[tuple[dict, str]]) -> list[dict]:
        if concurrent_episodes > 1 and len(pairs) > 1:
            with ThreadPoolExecutor(max_workers=min(concurrent_episodes, len(pairs))) as pool:
                return list(pool.map(lambda p: env.evaluate_task(p[0], p[1]), pairs))
        return [env.evaluate_task(cfg, tid) for cfg, tid in pairs]

    comp = [o for o in observations if o.complete] or list(observations)
    q = np.array([o.q for o in comp], dtype=float)
    t = np.array([o.t for o in comp], dtype=float)
    l = np.array([o.l for o in comp], dtype=float)
    front_idx = strict_front_3d(q, t, l)
    pts = []
    for i in front_idx:
        cfg = comp[i].config
        recs = _eval_batch([(cfg, tid) for tid in env.test_ids])
        pts.append(
            {
                "key": PC.key_v2(cfg),
                "plan": PC.describe(cfg),
                "q": round(float(np.mean([r["quality"] for r in recs])), 4),
                "t": round(float(np.mean([r["tokens"] for r in recs])), 1),
                "l": round(float(np.mean([r["latency_s"] for r in recs])), 2),
            }
        )
    out = {
        "test_best_q": round(max((p["q"] for p in pts), default=0.0), 4),
        "test_pareto_tokens": _pareto_2d(pts, "t"),
        "test_pareto_latency": _pareto_2d(pts, "l"),
    }

    # Also evaluate under the same dynamic plan selector (Paper Section 7.5, Figs. 4b-4c)
    full_dev = [
        o
        for o in comp
        if PC.key_v2(o.config) in receipts
        and all(tid in receipts[PC.key_v2(o.config)] for tid in env.dev_ids)
    ]
    if len(full_dev) >= 2 and len(env.dev_ids) >= 3:
        retained = near_frontier_candidates(full_dev, eps_q=0.02, eps_c=0.25) or full_dev
        cfgs = [r.config for r in retained]
        n_q, n_c = len(env.dev_ids), len(cfgs)
        obs_q = np.zeros((n_q, n_c), dtype=float)
        obs_t = np.zeros((n_q, n_c), dtype=float)
        obs_l = np.zeros((n_q, n_c), dtype=float)
        for ci, cfg in enumerate(cfgs):
            recs = receipts[PC.key_v2(cfg)]
            for qi, tid in enumerate(env.dev_ids):
                obs_q[qi, ci] = float(recs[tid]["quality"])
                obs_t[qi, ci] = float(recs[tid]["tokens"])
                obs_l[qi, ci] = float(recs[tid]["latency_s"])
        p_feats = np.array([plan_features(PC.plan_of(c)) for c in cfgs], dtype=float)
        q_embs_dev = np.array([env.task_embs[tid] for tid in env.dev_ids], dtype=float)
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
        oof = pred.fit(p_feats, q_embs_dev, y_dev)
        ref_costs = compute_reference_costs(obs_t, obs_l)
        sweep = offline_replay_sweep(oof, obs_q, obs_t, obs_l, ref_costs, DEFAULT_LAMBDA_GRID)
        cal = calibrate_lambda(sweep, float(max(r.q for r in retained)), ref_costs=ref_costs)
        router = DynamicPlanRouter(cfgs, p_feats, pred, ref_costs, cal["lambda"])
        dyn_recs = _eval_batch(
            [(router.select(env.task_embs[tid])[1], tid) for tid in env.test_ids]
        )
        out["dynamic_test"] = {
            "q": round(float(np.mean([r["quality"] for r in dyn_recs])), 4),
            "tokens_k": round(float(np.mean([r["tokens"] for r in dyn_recs]) / 1000.0), 2),
            "latency_s": round(float(np.mean([r["latency_s"] for r in dyn_recs])), 2),
        }
    return out


def _kfold_kernel_comparison(
    fcodec: FeatureCodec, codec: PC.CodecV2, observations, *, k_folds: int, seed: int
) -> dict:
    comp = [o for o in observations if o.complete] or list(observations)
    n = len(comp)
    k = min(k_folds, n)
    if k < 2:
        return {}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    pred_s_all = np.zeros((n, 3), dtype=float)
    pred_l_all = np.zeros((n, 3), dtype=float)
    true_all = np.array(
        [[o.q, np.log(max(o.t, 1.0)), np.log(max(o.l, 1e-3))] for o in comp],
        dtype=float,
    )
    for fold in range(k):
        va_idx = [int(perm[i]) for i in range(n) if i % k == fold]
        tr_idx = [int(perm[i]) for i in range(n) if i % k != fold]
        if not va_idx or len(tr_idx) < 2:
            continue
        tr_obs = [comp[i] for i in tr_idx]
        va_obs = [comp[i] for i in va_idx]
        obj = ObjectiveSpec.from_observations(tr_obs)
        sgp = fit_structure_gp(fcodec, tr_obs, obj, seed=seed + fold, maxiter=60)
        lgp = fit_latent_gp(codec, tr_obs, obj, seed=seed + fold, maxiter=60)
        x_va_s = torch.tensor(
            [fcodec.encode(o.config) for o in va_obs], dtype=torch.double
        )
        x_va_l = codec.encode_many([o.config for o in va_obs])
        with torch.no_grad():
            ps_norm = sgp.posterior(x_va_s).mean.numpy()
            pl_norm = lgp.posterior(x_va_l).mean.numpy()
        # Denormalize from ObjectiveSpec [0, 1]^3 back to (Q, -ln T, -ln L), then to (Q, ln T, ln L)
        lo_arr = np.asarray(obj.lo, dtype=float)
        span_arr = np.asarray(obj.span, dtype=float)
        ps = lo_arr + ps_norm * span_arr
        pl = lo_arr + pl_norm * span_arr
        for j, idx in enumerate(va_idx):
            pred_s_all[idx] = [ps[j, 0], -ps[j, 1], -ps[j, 2]]
            pred_l_all[idx] = [pl[j, 0], -pl[j, 1], -pl[j, 2]]

    def _with_quality_mape(pred_arr: np.ndarray, true_arr: np.ndarray) -> dict:
        m = evaluate_predictions(pred_arr, true_arr)
        q_true = np.maximum(np.abs(true_arr[:, 0]), 1e-3)
        m["quality"]["mape_pct"] = round(
            float(np.mean(np.abs(pred_arr[:, 0] - true_arr[:, 0]) / q_true) * 100.0), 3
        )
        return m

    return {
        "n_plans": n,
        "k_folds": k,
        "structure_gp": _with_quality_mape(pred_s_all, true_all),
        "latent_gp": _with_quality_mape(pred_l_all, true_all),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 4: Ablation Studies and Component Analyses (Section 7.5 & Table 7)."
    )
    ap.add_argument(
        "--dataset",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    ap.add_argument("--vae-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_threads()
    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp4_ablations" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = 7 if args.mode == "smoke" else 50
    env = load_benchmark_runtime(
        args.dataset,
        args.mode,
        rt,
        n_train_smoke=75,
        n_dev_smoke=15,
        n_test_smoke=10,
        seed=args.seed,
    )

    default_dim = 16 if args.mode == "smoke" else 32
    vae_dims = (8, 16) if args.mode == "smoke" else (8, 16, 32, 64)
    vae_ablation = {}
    ckpt_default = args.vae_ckpt
    vae_device = "cpu" if args.mode == "smoke" else args.device

    for d in vae_dims:
        vdir = out_dir / f"vae_d{d}"
        ep = 1 if args.mode == "smoke" else 15
        existing = rt.results_dir / "phase1_vae" / f"vae_d{d}_ep{ep}.pt"
        if args.mode == "full" and existing.exists():
            ckpt_here = existing
            _, vm_metrics = load_checkpoint(existing, device="cpu")
            val_m = vm_metrics.get("val", {})
            vae_ablation[f"d={d}"] = {
                "reused_checkpoint": str(existing),
                "valid": val_m.get("valid"),
                "exact": val_m.get("exact"),
            }
        else:
            _, vm = train_plan_vae(
                d=d,
                n_train=48 if args.mode == "smoke" else 1_000_000,
                n_val=16 if args.mode == "smoke" else 20_000,
                epochs=ep,
                batch_size=24 if args.mode == "smoke" else 512,
                layers=1 if args.mode == "smoke" else 6,
                d_model=32 if args.mode == "smoke" else 128,
                heads=4 if args.mode == "smoke" else 8,
                ffn_enc=64 if args.mode == "smoke" else 512,
                ffn_dec=64 if args.mode == "smoke" else 256,
                seed=args.seed,
                device=vae_device,
                out_dir=vdir,
            )
            vae_ablation[f"d={d}"] = {
                "valid": vm["val"]["valid"],
                "exact": vm["val"]["exact"],
            }
            ckpt_here = vdir / f"vae_d{d}_ep{ep}.pt"
        # Explicitly keep d=32 (full) or d=16 (smoke) as default codec; never overwrite with d=64
        if ckpt_default is None and d == default_dim:
            ckpt_default = ckpt_here

    codec = PC.load_codec(ckpt_default, device="cpu")
    base_kw = dict(
        dataset=args.dataset,
        budget=budget,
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

    # Run joint COAT first to obtain the 10 shared initial plans for strategy comparisons
    joint_res = run_coat_exploration(
        codec,
        env.dev_ids,
        env.evaluate_task,
        ExplorationConfig(**base_kw),
        prepare_context_fn=env.prepare_context,
        run_agent_fn=env.run_agent,
    )
    n_init = 5 if args.mode == "smoke" else 10
    shared_init = [o.config for o in joint_res["observations"][:n_init]]
    full_obs = joint_res["observations"]

    arms = {
        "plan_only": ExplorationConfig(
            **{**base_kw, "search_mode": "plan_only", "warm_start_configs": shared_init}
        ),
        "param_only": ExplorationConfig(
            **{**base_kw, "search_mode": "param_only"}
        ),
        "alternating": ExplorationConfig(
            **{**base_kw, "search_mode": "alternating", "warm_start_configs": shared_init}
        ),
        "wo_structure_gp": ExplorationConfig(
            **{**base_kw, "use_structure_gp": False, "warm_start_configs": shared_init}
        ),
        "wo_pruning": ExplorationConfig(
            **{
                **base_kw,
                "use_materialization_reuse": False,
                "use_early_pruning": False,
                "warm_start_configs": shared_init,
            }
        ),
        "wo_materialization_reuse": ExplorationConfig(
            **{
                **base_kw,
                "use_materialization_reuse": False,
                "use_early_pruning": True,
                "warm_start_configs": shared_init,
            }
        ),
        "wo_early_pruning": ExplorationConfig(
            **{
                **base_kw,
                "use_materialization_reuse": True,
                "use_early_pruning": False,
                "warm_start_configs": shared_init,
            }
        ),
        "wo_llm_proposer": ExplorationConfig(
            **{**base_kw, "use_llm_proposer": False, "warm_start_configs": shared_init}
        ),
        "wo_local_refinement": ExplorationConfig(
            **{**base_kw, "use_local_refinement": False, "warm_start_configs": shared_init}
        ),
    }

    k_folds = 3 if args.mode == "smoke" else 5
    arm_results = {}
    arm_obs = {"joint_coat": joint_res["observations"]}
    arm_curves = {"joint_coat": joint_res["nhv_curve"]}
    arm_results["joint_coat"] = {
        "final_nhv": joint_res["final_nhv"],
        "nhv_curve": joint_res["nhv_curve"],
        "wall_seconds": joint_res["wall_seconds"],
        "cum_exec_tokens_m": joint_res["cum_exec_tokens_m"],
        "channel_counts": joint_res["channel_counts"],
        "pruning": joint_res["pruning"],
        **_evaluate_dev_frontier_on_test(
            joint_res["observations"],
            joint_res["receipts"],
            env,
            k_folds=k_folds,
            seed=args.seed,
            fast=(args.mode == "smoke"),
            concurrent_episodes=base_kw["concurrent_episodes"],
        ),
    }

    for name, ecfg in arms.items():
        res = run_coat_exploration(
            codec,
            env.dev_ids,
            env.evaluate_task,
            ecfg,
            prepare_context_fn=env.prepare_context,
            run_agent_fn=env.run_agent,
        )
        arm_obs[name] = res["observations"]
        arm_curves[name] = res["nhv_curve"]
        test_summary = _evaluate_dev_frontier_on_test(
            res["observations"],
            res["receipts"],
            env,
            k_folds=k_folds,
            seed=args.seed,
            fast=(args.mode == "smoke"),
            concurrent_episodes=base_kw["concurrent_episodes"],
        )
        arm_results[name] = {
            "final_nhv": res["final_nhv"],
            "nhv_curve": res["nhv_curve"],
            "wall_seconds": res["wall_seconds"],
            "cum_exec_tokens_m": res["cum_exec_tokens_m"],
            "channel_counts": res["channel_counts"],
            "pruning": res["pruning"],
            **test_summary,
        }

    llm_dec = run_llm_decoder_baseline(
        env.dev_ids,
        env.evaluate_task,
        dataset=args.dataset,
        budget=budget,
        seed=args.seed,
        init_configs=shared_init,
        url=rt.proposer_url,
        api_key=rt.proposer_api_key,
        model=rt.proposer_model,
        offline_proposer=(args.mode == "smoke"),
        prepare_context_fn=env.prepare_context,
        run_agent_fn=env.run_agent,
        mini_batch_frac=0.25 if args.mode == "smoke" else 0.05,
        concurrent_episodes=base_kw["concurrent_episodes"],
    )
    arm_obs["llm_decoder"] = llm_dec["observations"]
    arm_curves["llm_decoder"] = llm_dec["nhv_curve"]
    arm_results["llm_decoder"] = {
        "final_nhv": llm_dec["final_nhv"],
        "nhv_curve": llm_dec["nhv_curve"],
        "wall_seconds": llm_dec["wall_seconds"],
        "cum_exec_tokens_m": llm_dec["cum_exec_tokens_m"],
        **_evaluate_dev_frontier_on_test(
            llm_dec["observations"],
            llm_dec["receipts"],
            env,
            k_folds=k_folds,
            seed=args.seed,
            fast=(args.mode == "smoke"),
            concurrent_episodes=base_kw["concurrent_episodes"],
        ),
    }

    wo_vae_disc = run_wo_vae_discrete_baseline(
        env.dev_ids,
        env.evaluate_task,
        dataset=args.dataset,
        budget=budget,
        n_proposals=64 if args.mode == "smoke" else 1000,
        seed=args.seed,
        init_configs=shared_init,
        url=rt.proposer_url,
        api_key=rt.proposer_api_key,
        model=rt.proposer_model,
        offline_proposer=(args.mode == "smoke"),
        prepare_context_fn=env.prepare_context,
        run_agent_fn=env.run_agent,
        mini_batch_frac=0.25 if args.mode == "smoke" else 0.05,
        concurrent_episodes=base_kw["concurrent_episodes"],
    )
    arm_obs["wo_vae_discrete"] = wo_vae_disc["observations"]
    arm_curves["wo_vae_discrete"] = wo_vae_disc["nhv_curve"]
    arm_results["wo_vae_discrete"] = {
        "final_nhv": wo_vae_disc["final_nhv"],
        "nhv_curve": wo_vae_disc["nhv_curve"],
        "wall_seconds": wo_vae_disc["wall_seconds"],
        "cum_exec_tokens_m": wo_vae_disc["cum_exec_tokens_m"],
        **_evaluate_dev_frontier_on_test(
            wo_vae_disc["observations"],
            wo_vae_disc["receipts"],
            env,
            k_folds=k_folds,
            seed=args.seed,
            fast=(args.mode == "smoke"),
            concurrent_episodes=base_kw["concurrent_episodes"],
        ),
    }

    # Section 7.1: recompute NHV across all ablation arms using shared group bounds.
    shared_bounds = compute_nhv_bounds(list(arm_obs.values()))
    for name, obs_list in arm_obs.items():
        arm_results[name]["nhv_curve"] = recompute_nhv_curve(
            obs_list, arm_curves[name], shared_bounds
        )
        arm_results[name]["final_nhv"] = round(
            normalized_hv(obs_list, bounds=shared_bounds), 4
        )

    fcodec = FeatureCodec(codec.space, PC.plan_of)
    kernel_cmp = _kfold_kernel_comparison(
        fcodec, codec, full_obs, k_folds=k_folds, seed=args.seed
    )

    report = {
        "dataset": args.dataset,
        "mode": args.mode,
        "vae_default_dim": default_dim,
        "split_sizes": env.split_sizes(),
        "stage1_pruning_funnel": stage1_pruning_funnel(
            max_ops=5 if args.mode == "smoke" else None
        ),
        "vae_dim_ablation": vae_ablation,
        "surrogate_kernel_comparison": kernel_cmp,
        "nhv_bounds": format_nhv_bounds(shared_bounds),
        "ablation_arms": arm_results,
    }
    out_file = out_dir / "ablations_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"output": str(out_file), "arms": list(arm_results.keys())}, indent=2
        )
    )


if __name__ == "__main__":
    main()
