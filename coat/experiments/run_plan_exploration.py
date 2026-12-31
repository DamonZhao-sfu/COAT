from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_json_config, load_runtime_config
from coat.experiments.common import load_benchmark_runtime, resolve_vae_checkpoint
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    compute_nhv_bounds,
    format_nhv_bounds,
    normalized_hv,
    recompute_nhv_curve,
)
from coat.optimizer.baselines import (
    run_discrete_gp_baseline,
    run_motpe_baseline,
    run_rag_pe_baseline,
    run_smac3_baseline,
    run_sobol_baseline,
)
from coat.optimizer.engine import ExplorationConfig, run_coat_exploration
from coat.router.calibration import (
    compute_reference_costs,
    select_table5_operating_point,
)
from coat.router.pruning import strict_front_3d


def _serialize_obs(obs_list) -> list[dict]:
    return [
        {
            "key": PC.key_v2(o.config),
            "plan": PC.describe(o.config),
            "config": o.config,
            "q": round(o.q, 4),
            "t": round(o.t, 1),
            "l": round(o.l, 2),
            "complete": o.complete,
            "n_tasks": o.n_tasks,
            "reused_tasks": o.reused_tasks,
            "channel": o.channel,
        }
        for o in obs_list
    ]


def _pareto_2d(rows: list[dict], cost_key: str) -> list[dict]:
    front = []
    best_q = -1e9
    for r in sorted(rows, key=lambda x: (x[cost_key], -x["q"])):
        if r["q"] > best_q + 1e-9:
            front.append(r)
            best_q = r["q"]
    return front


def _pareto_3d(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    q = np.array([float(r["q"]) for r in rows], dtype=float)
    t = np.array([float(r["t"]) for r in rows], dtype=float)
    l = np.array([float(r["l"]) for r in rows], dtype=float)
    idx = strict_front_3d(q, t, l)
    return [rows[i] for i in idx]


def _evaluate_frontier_on_test(
    obs_list, test_ids, eval_fn, *, concurrent_episodes: int = 1
) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    comp = [o for o in obs_list if o.complete] or obs_list
    q = np.array([o.q for o in comp], dtype=float)
    t = np.array([o.t for o in comp], dtype=float)
    l = np.array([o.l for o in comp], dtype=float)
    front_idx = strict_front_3d(q, t, l)
    out = []
    for i in front_idx:
        o = comp[i]
        if concurrent_episodes > 1 and len(test_ids) > 1:
            with ThreadPoolExecutor(max_workers=min(concurrent_episodes, len(test_ids))) as pool:
                recs = list(pool.map(lambda tid: eval_fn(o.config, tid), test_ids))
        else:
            recs = [eval_fn(o.config, tid) for tid in test_ids]
        out.append(
            {
                "key": PC.key_v2(o.config),
                "plan": PC.describe(o.config),
                "q": round(float(np.mean([r["quality"] for r in recs])), 4),
                "t": round(float(np.mean([r["tokens"] for r in recs])), 1),
                "l": round(float(np.mean([r["latency_s"] for r in recs])), 2),
            }
        )
    return out


def _run_single_seed(
    *,
    args,
    seed: int,
    rt,
    codec: PC.CodecV2,
    out_dir: Path,
    budget: int,
) -> dict:
    env = load_benchmark_runtime(
        args.dataset,
        args.mode,
        rt,
        n_train_smoke=75,
        n_dev_smoke=15,
        n_test_smoke=10,
        seed=seed,
    )
    dev_ids, test_ids = env.dev_ids, env.test_ids
    eval_fn = env.evaluate_task
    mb_frac = 0.25 if args.mode == "smoke" else 0.05
    conc = 1 if args.mode == "smoke" else 16
    ordered_methods = (
        ["coat"] + [m for m in args.methods if m != "coat"]
        if "coat" in args.methods
        else list(args.methods)
    )

    method_dev_obs = {}
    method_test_pts = {}
    method_meta = {}
    shared_init_configs: list[dict] = []
    coat_dev_receipts: dict[str, dict[str, dict]] = {}

    for m in ordered_methods:
        if m == "coat":
            ecfg = ExplorationConfig.from_defaults(
                dataset=args.dataset,
                budget=budget,
                n_sobol_init=2 if args.mode == "smoke" else 5,
                n_seed_init=2 if args.mode == "smoke" else 3,
                n_llm_init=1 if args.mode == "smoke" else 2,
                n_global_pool=16 if args.mode == "smoke" else 1024,
                pcn_chains=4 if args.mode == "smoke" else 6,
                pcn_steps=4 if args.mode == "smoke" else 16,
                mc_samples=8 if args.mode == "smoke" else 32,
                offline_proposer=(args.mode == "smoke"),
                proposer_url=rt.proposer_url,
                proposer_api_key=rt.proposer_api_key,
                proposer_model=rt.proposer_model,
                seed=seed,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
            )
            res = run_coat_exploration(
                codec,
                dev_ids,
                eval_fn,
                ecfg,
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
            n_init = 5 if args.mode == "smoke" else 10
            shared_init_configs = [o.config for o in res["observations"][:n_init]]
            coat_dev_receipts = res["receipts"]
        elif m == "sobol":
            res = run_sobol_baseline(
                dev_ids,
                eval_fn,
                budget=budget,
                seed=seed,
                init_configs=shared_init_configs,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
        elif m == "mo_tpe":
            res = run_motpe_baseline(
                dev_ids,
                eval_fn,
                budget=budget,
                seed=seed,
                init_configs=shared_init_configs,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
        elif m == "smac3":
            res = run_smac3_baseline(
                dev_ids,
                eval_fn,
                budget=budget,
                seed=seed,
                init_configs=shared_init_configs,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
                allow_rf_fallback=(args.mode == "smoke"),
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
        elif m == "discrete_gp_parego":
            res = run_discrete_gp_baseline(
                dev_ids,
                eval_fn,
                acquisition="qlognparego",
                budget=budget,
                pool_size=16 if args.mode == "smoke" else 1024,
                seed=seed,
                init_configs=shared_init_configs,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
        elif m == "rag_pe":
            res = run_rag_pe_baseline(
                dev_ids,
                eval_fn,
                budget=budget,
                pool_size=16 if args.mode == "smoke" else 1024,
                seed=seed,
                init_configs=shared_init_configs,
                mini_batch_frac=mb_frac,
                concurrent_episodes=conc,
                prepare_context_fn=env.prepare_context,
                run_agent_fn=env.run_agent,
            )
        else:
            raise ValueError(f"unsupported method: {m}")

        test_pts = _evaluate_frontier_on_test(
            res["observations"], test_ids, eval_fn, concurrent_episodes=conc
        )
        method_dev_obs[m] = res["observations"]
        method_test_pts[m] = test_pts
        method_meta[m] = {
            "final_nhv": res["final_nhv"],
            "cum_exec_tokens_m": res["cum_exec_tokens_m"],
            "nhv_curve": res["nhv_curve"],
            "dev_observations": _serialize_obs(res["observations"]),
            "test_points": test_pts,
            "test_pareto_tokens": _pareto_2d(test_pts, "t"),
            "test_pareto_latency": _pareto_2d(test_pts, "l"),
            "wall_seconds": res["wall_seconds"],
            **({"backend": res["backend"]} if "backend" in res else {}),
        }

    shared_bounds = compute_nhv_bounds(list(method_dev_obs.values()))
    for m, obs_list in method_dev_obs.items():
        method_meta[m]["nhv_curve"] = recompute_nhv_curve(
            obs_list, method_meta[m]["nhv_curve"], shared_bounds
        )
        method_meta[m]["final_nhv"] = round(
            normalized_hv(obs_list, bounds=shared_bounds), 4
        )

    return {
        "seed": seed,
        "split_sizes": env.split_sizes(),
        "nhv_bounds": format_nhv_bounds(shared_bounds),
        "methods": method_meta,
        "method_test_pts": method_test_pts,
        "coat_dev_receipts": coat_dev_receipts,
    }


def main() -> None:
    defaults = load_json_config("coat_default.json").get("phase2_exploration", {})
    ap = argparse.ArgumentParser(
        description="Experiment 2: Multi-Objective Plan Exploration (Section 7.3 & Table 5)."
    )
    ap.add_argument(
        "--dataset",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        default=[
            "coat",
            "sobol",
            "mo_tpe",
            "smac3",
            "discrete_gp_parego",
            "rag_pe",
        ],
    )
    ap.add_argument("--budget", type=int, default=int(defaults.get("budget", 50)))
    ap.add_argument("--vae-ckpt", type=Path, default=None)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()

    configure_cpu_threads()
    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp2_plan_exploration" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = 8 if args.mode == "smoke" else args.budget
    seeds = list(args.seeds) if args.seeds else ([args.seed] if args.mode == "smoke" else [0, 1, 2])

    ckpt_path = resolve_vae_checkpoint(
        args.vae_ckpt,
        rt.results_dir,
        args.mode,
        fallback_dir=out_dir,
        target_dim=32,
        seed=seeds[0],
    )
    codec = PC.load_codec(ckpt_path, device="cpu")

    per_seed_runs = [
        _run_single_seed(
            args=args, seed=s, rt=rt, codec=codec, out_dir=out_dir, budget=budget
        )
        for s in seeds
    ]
    primary = per_seed_runs[0]

    # Aggregate 3-seed TEST frontiers and mean +/- SE NHV per method
    aggregated_methods = {}
    all_test_points: list[dict] = []
    method_test_frontiers: dict[str, list[dict]] = {}
    for m in primary["methods"]:
        nhvs = [r["methods"][m]["final_nhv"] for r in per_seed_runs]
        toks = [r["methods"][m]["cum_exec_tokens_m"] for r in per_seed_runs]
        merged_by_key: dict[str, list[dict]] = {}
        for r in per_seed_runs:
            for pt in r["method_test_pts"][m]:
                merged_by_key.setdefault(pt["key"], []).append(pt)
        pooled_test = [
            {
                "key": k,
                "plan": pts[0]["plan"],
                "q": round(float(np.mean([p["q"] for p in pts])), 4),
                "t": round(float(np.mean([p["t"] for p in pts])), 1),
                "l": round(float(np.mean([p["l"] for p in pts])), 2),
            }
            for k, pts in merged_by_key.items()
        ]
        front_3d = _pareto_3d(pooled_test)
        method_test_frontiers[m] = front_3d
        all_test_points.extend(front_3d)
        aggregated_methods[m] = {
            **primary["methods"][m],
            "dev_observations_by_seed": {
                str(r["seed"]): r["methods"][m]["dev_observations"]
                for r in per_seed_runs
            },
            "final_nhv": round(float(np.mean(nhvs)), 4),
            "final_nhv_se": round(
                float(np.std(nhvs, ddof=1) / np.sqrt(len(nhvs))) if len(nhvs) > 1 else 0.0,
                4,
            ),
            "cum_exec_tokens_m": round(float(np.mean(toks)), 4),
            "test_frontier_3d": front_3d,
            "test_pareto_tokens": _pareto_2d(front_3d, "t"),
            "test_pareto_latency": _pareto_2d(front_3d, "l"),
        }

    # Paper Table 5 & Section 7.3 (Eq. 8): shared quality targets at 100%, 95%, and 90%
    # of COAT (fixed)'s best TEST quality; select lowest-cost feasible point on each method's
    # TEST frontier under Eq. (8) with w_T = w_L = 0.5 and NO fallback ('n/a' if unreachable).
    anchor_method = "coat" if "coat" in method_test_frontiers else next(iter(method_test_frontiers))
    anchor_pts = method_test_frontiers[anchor_method]
    coat_fixed_peak_test_q = round(
        max((float(pt["q"]) for pt in anchor_pts), default=0.0), 4
    )
    shared_ref_costs = compute_reference_costs(
        np.array([float(pt["t"]) for pt in all_test_points], dtype=float),
        np.array([float(pt["l"]) for pt in all_test_points], dtype=float),
    )

    matched = {}
    for pct in (100, 95, 90):
        q_target = round(coat_fixed_peak_test_q * (pct / 100.0), 3)
        per_method = {}
        for m, front in method_test_frontiers.items():
            pick = select_table5_operating_point(
                front, q_target, shared_ref_costs, w_t=0.5, w_l=0.5
            )
            if pick is None:
                per_method[m] = "n/a"
            else:
                per_method[m] = {
                    "plan": pick["plan"],
                    "test_q": pick["q"],
                    "test_tokens": pick["t"],
                    "test_latency_s": pick["l"],
                }
        matched[f"{pct}%"] = {
            "target_anchor": "coat_fixed_test_peak",
            "q_target": q_target,
            "methods": per_method,
        }

    summary = {
        "dataset": args.dataset,
        "mode": args.mode,
        "seeds": seeds,
        "budget": budget,
        "split_sizes": primary["split_sizes"],
        "nhv_bounds": primary["nhv_bounds"],
        "coat_fixed_peak_test_q": coat_fixed_peak_test_q,
        "shared_ref_costs": shared_ref_costs,
        "methods": aggregated_methods,
        "matched_quality_test": matched,
    }

    def _compact_receipts(receipt_map: dict) -> dict:
        return {
            k: {
                tid: {
                    "quality": float(r["quality"]),
                    "tokens": float(r["tokens"]),
                    "latency_s": float(r["latency_s"]),
                }
                for tid, r in recs.items()
            }
            for k, recs in receipt_map.items()
        }

    # Export per-seed COAT DEV receipts (plus seed-0 alias) so exp3 can reuse any/all seeds.
    for run in per_seed_runs:
        if run["coat_dev_receipts"]:
            (out_dir / f"coat_dev_receipts_seed{run['seed']}.json").write_text(
                json.dumps(_compact_receipts(run["coat_dev_receipts"]), indent=2),
                encoding="utf-8",
            )
    if primary["coat_dev_receipts"]:
        (out_dir / "coat_dev_receipts.json").write_text(
            json.dumps(_compact_receipts(primary["coat_dev_receipts"]), indent=2),
            encoding="utf-8",
        )

    out_file = out_dir / "exploration_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps({k: v["final_nhv"] for k, v in summary["methods"].items()}, indent=2)
    )


if __name__ == "__main__":
    main()
