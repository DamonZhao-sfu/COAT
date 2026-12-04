from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.baselines import (
    run_discrete_gp_baseline,
    run_motpe_baseline,
    run_smac3_baseline,
    run_sobol_baseline,
)
from coat.optimizer.engine import ExplorationConfig, run_coat_exploration
from coat.vae.train import train_plan_vae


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


def _evaluate_frontier_on_test(obs_list, test_ids, eval_fn) -> list[dict]:
    comp = [o for o in obs_list if o.complete] or obs_list
    out = []
    for o in comp:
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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 2: Multi-Objective Plan Exploration (Section 7.3)."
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
            "discrete_gp_nehvi",
        ],
    )
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--vae-ckpt", type=Path, default=None)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    configure_cpu_threads()
    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp2_plan_exploration" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = 8 if args.mode == "smoke" else args.budget
    env = load_benchmark_runtime(
        args.dataset,
        args.mode,
        rt,
        n_train_smoke=70,
        n_dev_smoke=20,
        n_test_smoke=10,
        seed=args.seed,
    )
    dev_ids, test_ids = env.dev_ids, env.test_ids
    eval_fn = env.evaluate_task

    ckpt_path = args.vae_ckpt
    if ckpt_path is None:
        cands = (
            sorted((rt.results_dir / "phase1_vae").glob("vae_d*.pt"))
            if (rt.results_dir / "phase1_vae").exists()
            else []
        )
        ckpt_path = cands[-1] if cands else None
    if ckpt_path is None or not ckpt_path.exists():
        vae_dir = out_dir / "vae_tmp"
        d_val = 16 if args.mode == "smoke" else 32
        train_plan_vae(
            d=d_val,
            n_train=48,
            n_val=16,
            epochs=1,
            batch_size=24,
            layers=1,
            d_model=32,
            heads=4,
            seed=args.seed,
            device="cpu",
            out_dir=vae_dir,
        )
        ckpt_path = vae_dir / f"vae_d{d_val}_ep1.pt"
    codec = PC.load_codec(ckpt_path, device="cpu")

    summary = {
        "dataset": args.dataset,
        "mode": args.mode,
        "budget": budget,
        "split_sizes": env.split_sizes(),
        "methods": {},
    }
    method_dev_obs = {}
    method_test_by_key = {}
    for m in args.methods:
        if m == "coat":
            ecfg = ExplorationConfig(
                dataset=args.dataset,
                budget=budget,
                n_sobol_init=2 if args.mode == "smoke" else 5,
                n_seed_init=2 if args.mode == "smoke" else 3,
                n_llm_init=1 if args.mode == "smoke" else 2,
                n_global_pool=16 if args.mode == "smoke" else 64,
                pcn_chains=4 if args.mode == "smoke" else 10,
                pcn_steps=4 if args.mode == "smoke" else 20,
                pcn_batch=2 if args.mode == "smoke" else 4,
                mc_samples=8 if args.mode == "smoke" else 32,
                offline_llm_fallback=(args.mode == "smoke" or not rt.proposer_api_key),
                proposer_url=rt.proposer_url,
                proposer_api_key=rt.proposer_api_key,
                proposer_model=rt.proposer_model,
                seed=args.seed,
                mini_batch_frac=0.25 if args.mode == "smoke" else 0.05,
            )
            res = run_coat_exploration(codec, dev_ids, eval_fn, ecfg)
        elif m == "sobol":
            res = run_sobol_baseline(dev_ids, eval_fn, budget=budget, seed=args.seed)
        elif m == "mo_tpe":
            res = run_motpe_baseline(dev_ids, eval_fn, budget=budget, seed=args.seed)
        elif m == "smac3":
            res = run_smac3_baseline(dev_ids, eval_fn, budget=budget, seed=args.seed)
        elif m == "discrete_gp_parego":
            res = run_discrete_gp_baseline(
                dev_ids,
                eval_fn,
                acquisition="qlognparego",
                budget=budget,
                pool_size=16 if args.mode == "smoke" else 64,
                seed=args.seed,
            )
        elif m == "discrete_gp_nehvi":
            res = run_discrete_gp_baseline(
                dev_ids,
                eval_fn,
                acquisition="qlognehvi",
                budget=budget,
                pool_size=16 if args.mode == "smoke" else 64,
                seed=args.seed,
            )
        else:
            raise ValueError(f"unsupported method: {m}")

        test_pts = _evaluate_frontier_on_test(res["observations"], test_ids, eval_fn)
        method_dev_obs[m] = res["observations"]
        method_test_by_key[m] = {pt["key"]: pt for pt in test_pts}
        summary["methods"][m] = {
            "final_nhv": res["final_nhv"],
            "cum_exec_tokens_m": res["cum_exec_tokens_m"],
            "nhv_curve": res["nhv_curve"],
            "dev_observations": _serialize_obs(res["observations"]),
            "test_pareto_tokens": _pareto_2d(test_pts, "t"),
            "test_pareto_latency": _pareto_2d(test_pts, "l"),
            "wall_seconds": res["wall_seconds"],
        }

    if "sobol" in method_dev_obs:
        sobol_comp = [o for o in method_dev_obs["sobol"] if o.complete] or method_dev_obs["sobol"]
        sobol_peak_dev_q = max(o.q for o in sobol_comp)
        matched = {}
        for pct in (100, 95, 90):
            q_goal = sobol_peak_dev_q * (pct / 100.0)
            per_method = {}
            for m, obs_list in method_dev_obs.items():
                comp = [o for o in obs_list if o.complete] or obs_list
                feas = [o for o in comp if o.q >= q_goal - 1e-12] or [
                    max(comp, key=lambda o: o.q)
                ]
                pick = min(feas, key=lambda o: o.t + o.l * 1000.0)
                tpt = method_test_by_key[m][PC.key_v2(pick.config)]
                per_method[m] = {
                    "plan": tpt["plan"],
                    "dev_q": round(pick.q, 4),
                    "test_q": tpt["q"],
                    "test_tokens": tpt["t"],
                    "test_latency_s": tpt["l"],
                }
            matched[f"{pct}%"] = {
                "dev_q_goal": round(q_goal, 4),
                "methods": per_method,
            }
        summary["matched_quality_test"] = matched

    out_file = out_dir / "exploration_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps({k: v["final_nhv"] for k, v in summary["methods"].items()}, indent=2)
    )


if __name__ == "__main__":
    main()
