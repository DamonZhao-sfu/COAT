from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.acquisition import ObjectiveSpec
from coat.optimizer.baselines import run_llm_decoder_baseline
from coat.optimizer.engine import ExplorationConfig, run_coat_exploration
from coat.optimizer.latent_gp import fit_latent_gp
from coat.optimizer.pruning import stage1_pruning_funnel
from coat.optimizer.structure_gp import FeatureCodec, fit_structure_gp
from coat.router.pruning import strict_front_2d
from coat.vae.train import train_plan_vae


def _pareto_2d(rows: list[dict], cost_key: str) -> list[dict]:
    front = []
    best_q = -1e9
    for r in sorted(rows, key=lambda x: (x[cost_key], -x["q"])):
        if r["q"] > best_q + 1e-9:
            front.append(r)
            best_q = r["q"]
    return front


def _evaluate_dev_frontier_on_test(observations, test_ids, eval_fn) -> dict:
    comp = [o for o in observations if o.complete] or list(observations)
    q = np.array([o.q for o in comp], dtype=float)
    t = np.array([o.t for o in comp], dtype=float)
    l = np.array([o.l for o in comp], dtype=float)
    front_idx = sorted(set(strict_front_2d(q, t)) | set(strict_front_2d(q, l)))
    pts = []
    for i in front_idx:
        cfg = comp[i].config
        recs = [eval_fn(cfg, tid) for tid in test_ids]
        pts.append(
            {
                "key": PC.key_v2(cfg),
                "plan": PC.describe(cfg),
                "q": round(float(np.mean([r["quality"] for r in recs])), 4),
                "t": round(float(np.mean([r["tokens"] for r in recs])), 1),
                "l": round(float(np.mean([r["latency_s"] for r in recs])), 2),
            }
        )
    return {
        "test_best_q": round(max((p["q"] for p in pts), default=0.0), 4),
        "test_pareto_tokens": _pareto_2d(pts, "t"),
        "test_pareto_latency": _pareto_2d(pts, "l"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 4: Ablation Studies and Appendix Analyses (Section 7.5 & Appendices)."
    )
    ap.add_argument(
        "--dataset",
        choices=("alfworld", "scienceworld", "webshop"),
        default="scienceworld",
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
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
        n_train_smoke=70,
        n_dev_smoke=20,
        n_test_smoke=10,
        seed=args.seed,
    )

    vae_dims = (8, 16) if args.mode == "smoke" else (8, 16, 32, 64)
    vae_ablation = {}
    ckpt_default = None
    for d in vae_dims:
        vdir = out_dir / f"vae_d{d}"
        ep = 1 if args.mode == "smoke" else 15
        _, vm = train_plan_vae(
            d=d,
            n_train=48 if args.mode == "smoke" else 1_000_000,
            n_val=16 if args.mode == "smoke" else 20_000,
            epochs=ep,
            batch_size=24 if args.mode == "smoke" else 512,
            layers=1 if args.mode == "smoke" else 6,
            d_model=32 if args.mode == "smoke" else 128,
            heads=4 if args.mode == "smoke" else 8,
            seed=args.seed,
            device="cpu",
            out_dir=vdir,
        )
        vae_ablation[f"d={d}"] = {
            "valid": vm["val"]["valid"],
            "exact": vm["val"]["exact"],
        }
        ckpt_default = vdir / f"vae_d{d}_ep{ep}.pt"

    codec = PC.load_codec(ckpt_default, device="cpu")
    base_kw = dict(
        dataset=args.dataset,
        budget=budget,
        n_sobol_init=2 if args.mode == "smoke" else 5,
        n_seed_init=2 if args.mode == "smoke" else 3,
        n_llm_init=1 if args.mode == "smoke" else 2,
        n_global_pool=12 if args.mode == "smoke" else 64,
        pcn_chains=4 if args.mode == "smoke" else 10,
        pcn_steps=4 if args.mode == "smoke" else 20,
        pcn_batch=2 if args.mode == "smoke" else 4,
        mc_samples=8 if args.mode == "smoke" else 32,
        offline_llm_fallback=True,
        seed=args.seed,
        mini_batch_frac=0.25 if args.mode == "smoke" else 0.05,
    )

    arms = {
        "joint_coat": ExplorationConfig(**base_kw),
        "plan_only": ExplorationConfig(**{**base_kw, "search_mode": "plan_only"}),
        "param_only": ExplorationConfig(**{**base_kw, "search_mode": "param_only"}),
        "alternating": ExplorationConfig(**{**base_kw, "search_mode": "alternating"}),
        "wo_structure_gp": ExplorationConfig(**{**base_kw, "use_structure_gp": False}),
        "wo_pruning": ExplorationConfig(
            **{
                **base_kw,
                "use_materialization_reuse": False,
                "use_early_pruning": False,
            }
        ),
        "wo_llm_proposer": ExplorationConfig(**{**base_kw, "use_llm_proposer": False}),
        "wo_local_refinement": ExplorationConfig(
            **{**base_kw, "use_local_refinement": False}
        ),
    }

    arm_results = {}
    full_obs = None
    for name, ecfg in arms.items():
        res = run_coat_exploration(codec, env.dev_ids, env.evaluate_task, ecfg)
        if name == "joint_coat":
            full_obs = res["observations"]
        test_summary = _evaluate_dev_frontier_on_test(
            res["observations"], env.test_ids, env.evaluate_task
        )
        arm_results[name] = {
            "final_nhv": res["final_nhv"],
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
    )
    llm_test = _evaluate_dev_frontier_on_test(
        llm_dec["observations"], env.test_ids, env.evaluate_task
    )
    arm_results["llm_decoder"] = {
        "final_nhv": llm_dec["final_nhv"],
        "cum_exec_tokens_m": llm_dec["cum_exec_tokens_m"],
        **llm_test,
    }

    fcodec = FeatureCodec(codec.space, PC.plan_of)
    split = max(3, len(full_obs) - 3)
    tr_obs, va_obs = full_obs[:split], full_obs[split:]
    obj = ObjectiveSpec.from_observations(tr_obs)
    sgp = fit_structure_gp(fcodec, tr_obs, obj, seed=args.seed, maxiter=60)
    lgp = fit_latent_gp(codec, tr_obs, obj, seed=args.seed, maxiter=60)
    x_va_s = torch.tensor([fcodec.encode(o.config) for o in va_obs], dtype=torch.double)
    x_va_l = codec.encode_many([o.config for o in va_obs])
    y_va, _ = obj.tensors(va_obs)
    with torch.no_grad():
        pred_s = sgp.posterior(x_va_s).mean.numpy()
        pred_l = lgp.posterior(x_va_l).mean.numpy()
    y_np = y_va.numpy()
    kernel_cmp = {
        "structure_kernel_mae": round(float(np.mean(np.abs(pred_s - y_np))), 4),
        "latent_kernel_mae": round(float(np.mean(np.abs(pred_l - y_np))), 4),
        "structure_q_rho": round(
            float(spearmanr(pred_s[:, 0], y_np[:, 0])[0]) if len(va_obs) > 2 else 0.0, 4
        ),
    }

    report = {
        "dataset": args.dataset,
        "split_sizes": env.split_sizes(),
        "stage1_pruning_funnel": stage1_pruning_funnel(
            max_ops=5 if args.mode == "smoke" else None
        ),
        "vae_dim_ablation": vae_ablation,
        "surrogate_kernel_comparison": kernel_cmp,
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
