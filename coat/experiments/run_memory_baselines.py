from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.baselines.memory_systems import all_memory_baselines
from coat.config import load_runtime_config
from coat.experiments.common import load_benchmark_runtime


def evaluate_system(eval_fn, cfg: dict | None, task_ids: list[str]) -> dict:
    rows = [eval_fn(cfg, tid) for tid in task_ids]
    qs = np.array([r["quality"] for r in rows], dtype=float)
    ts = np.array([r["tokens"] for r in rows], dtype=float)
    ls = np.array([r["latency_s"] for r in rows], dtype=float)
    st = np.array([r["steps"] for r in rows], dtype=float)
    n = max(len(rows), 1)
    return {
        "n_tasks": len(rows),
        "quality_mean": round(float(qs.mean()), 4),
        "quality_se": round(float(qs.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0, 4),
        "tokens_k": round(float(ts.mean() / 1000.0), 2),
        "latency_s": round(float(ls.mean()), 2),
        "avg_steps": round(float(st.mean()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 1: End-to-End Comparison with Memory Systems (Section 7.2)."
    )
    ap.add_argument(
        "--datasets", nargs="+", default=["alfworld", "scienceworld", "webshop"]
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp1_memory_baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines = all_memory_baselines()
    results = {}

    for ds in args.datasets:
        brt = load_benchmark_runtime(
            ds,
            args.mode,
            rt,
            n_train_smoke=70,
            n_dev_smoke=20,
            n_test_smoke=10,
            seed=args.seed,
        )
        ds_res = {}
        for name, plan_cfg in baselines.items():
            ds_res[name] = evaluate_system(brt.evaluate_task, plan_cfg, brt.test_ids)
        results[ds] = ds_res

    out_file = out_dir / "memory_baselines_summary.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"output": str(out_file), "datasets": list(results.keys())}, indent=2
        )
    )


if __name__ == "__main__":
    main()
