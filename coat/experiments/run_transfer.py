from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import configure_cpu_threads, load_runtime_config
from coat.experiments.common import load_benchmark_runtime
from coat.optimizer import space as PC
from coat.optimizer.acquisition import normalized_hv
from coat.optimizer.engine import (
    ExplorationConfig,
    evaluate_plan_with_pruning,
    run_coat_exploration,
)
from coat.router.pruning import strict_front_2d
from coat.vae.train import train_plan_vae


def _extract_pareto_configs(observations) -> list[dict]:
    comp = [o for o in observations if o.complete] or list(observations)
    q = np.array([o.q for o in comp], dtype=float)
    cost = np.array([np.sqrt(o.t * o.l) for o in comp], dtype=float)
    idx = strict_front_2d(q, cost)
    return [comp[i].config for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 5: Cross-Dataset Transfer (Section 7.6)."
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
    extra = 4 if args.mode == "smoke" else args.extra_evals
    src_env = load_benchmark_runtime(
        args.source,
        args.mode,
        rt,
        n_train_smoke=56,
        n_dev_smoke=16,
        n_test_smoke=8,
        seed=args.seed,
    )
    tgt_env = load_benchmark_runtime(
        args.target,
        args.mode,
        rt,
        n_train_smoke=56,
        n_dev_smoke=16,
        n_test_smoke=8,
        seed=args.seed + 1,
    )

    cands = (
        sorted((rt.results_dir / "phase1_vae").glob("vae_d*.pt"))
        if (rt.results_dir / "phase1_vae").exists()
        else []
    )
    if cands:
        ckpt_path = cands[-1]
    else:
        vdir = out_dir / "vae_tmp"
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
            out_dir=vdir,
        )
        ckpt_path = vdir / f"vae_d{d_val}_ep1.pt"
    codec = PC.load_codec(ckpt_path, device="cpu")

    common_kw = dict(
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

    src_res = run_coat_exploration(
        codec,
        src_env.dev_ids,
        src_env.evaluate_task,
        ExplorationConfig(dataset=args.source, budget=src_budget, **common_kw),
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
            )
            obs_list.append(obs)
        return obs_list

    zero_shot_obs = _eval_configs_on_test(src_front, "zero_shot")

    transfer_plus = run_coat_exploration(
        codec,
        tgt_env.dev_ids,
        tgt_env.evaluate_task,
        ExplorationConfig(
            dataset=args.target,
            budget=len(src_front) + extra,
            warm_start_configs=src_front,
            **common_kw,
        ),
    )
    transfer_plus_front = _extract_pareto_configs(transfer_plus["observations"])
    transfer_plus_test_obs = _eval_configs_on_test(
        transfer_plus_front, "transfer_plus_test"
    )

    scratch = run_coat_exploration(
        codec,
        tgt_env.dev_ids,
        tgt_env.evaluate_task,
        ExplorationConfig(
            dataset=args.target, budget=len(src_front) + extra, **common_kw
        ),
    )
    scratch_front = _extract_pareto_configs(scratch["observations"])
    scratch_test_obs = _eval_configs_on_test(scratch_front, "from_scratch_test")

    report = {
        "source": args.source,
        "target": args.target,
        "source_splits": src_env.split_sizes(),
        "target_splits": tgt_env.split_sizes(),
        "transferred_plans": len(src_front),
        "zero_shot_test_nhv": round(normalized_hv(zero_shot_obs), 4),
        "transfer_plus_dev_nhv": transfer_plus["final_nhv"],
        "transfer_plus_test_nhv": round(normalized_hv(transfer_plus_test_obs), 4),
        "from_scratch_dev_nhv": scratch["final_nhv"],
        "from_scratch_test_nhv": round(normalized_hv(scratch_test_obs), 4),
    }
    out_file = out_dir / "transfer_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
