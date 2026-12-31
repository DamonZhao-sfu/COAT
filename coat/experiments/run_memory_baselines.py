from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from coat.baselines.memory_systems import BaseMemorySystem, all_memory_baselines
from coat.config import load_runtime_config
from coat.experiments.common import load_benchmark_runtime


def evaluate_system(
    brt,
    system: BaseMemorySystem,
    task_ids: list[str],
    *,
    concurrency: int = 1,
    runs: int = 1,
    base_seed: int = 0,
) -> dict:
    run_qs, run_ts, run_ls, run_st = [], [], [], []
    last_rows = []
    for run_idx in range(max(1, runs)):
        run_seed = base_seed + run_idx

        def _eval_one(tid: str) -> dict:
            q_text = (brt.task_texts or {}).get(tid, tid)
            q_emb = brt.task_embs[tid]
            prepared = system.retrieve(
                brt.store,
                brt.dataset,
                q_text,
                q_emb,
                runtime_cfg=brt.runtime_cfg,
                mode=brt.mode,
            )
            return brt.run_agent(None, tid, prepared, seed=run_seed)

        if concurrency > 1:
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                rows = list(ex.map(_eval_one, task_ids))
        else:
            rows = [_eval_one(tid) for tid in task_ids]
        last_rows = rows
        run_qs.append(float(np.mean([r["quality"] for r in rows])))
        run_ts.append(float(np.mean([r["tokens"] for r in rows])))
        run_ls.append(float(np.mean([r["latency_s"] for r in rows])))
        run_st.append(float(np.mean([r["steps"] for r in rows])))

    n_runs = len(run_qs)
    if n_runs > 1:
        q_se = float(np.std(run_qs, ddof=1) / np.sqrt(n_runs))
        se_kind = f"per_run_se_{n_runs}_runs"
    else:
        qs = np.array([r["quality"] for r in last_rows], dtype=float)
        q_se = float(qs.std(ddof=1) / np.sqrt(len(qs))) if len(qs) > 1 else 0.0
        se_kind = "per_task_se_1_run"
    return {
        "n_tasks": len(task_ids),
        "runs": n_runs,
        "concurrency": concurrency,
        "temperature": float(brt.runtime_cfg.temperature) if brt.runtime_cfg is not None else 0.0,
        "dynamic_policy": bool(system.dynamic_policy),
        "quality_mean": round(float(np.mean(run_qs)), 4),
        "quality_se": round(q_se, 4),
        "se_kind": se_kind,
        "tokens_k": round(float(np.mean(run_ts) / 1000.0), 2),
        "latency_s": round(float(np.mean(run_ls)), 2),
        "avg_steps": round(float(np.mean(run_st)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 1: End-to-End Comparison with Memory Systems (Section 7.2)."
    )
    ap.add_argument(
        "--datasets", nargs="+", default=["alfworld", "scienceworld", "webshop"]
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rt = load_runtime_config()
    out_dir = args.out or (rt.results_dir / "exp1_memory_baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    concurrency = (
        args.concurrency
        if args.concurrency is not None
        else (1 if args.mode == "smoke" else 16)
    )
    runs = args.runs if args.runs is not None else (1 if args.mode == "smoke" else 3)
    results = {}

    for ds in args.datasets:
        brt = load_benchmark_runtime(
            ds,
            args.mode,
            rt,
            n_train_smoke=75,
            n_dev_smoke=15,
            n_test_smoke=10,
            seed=args.seed,
        )
        baselines = all_memory_baselines()
        ds_res = {}
        for name, system in baselines.items():
            system.fit(
                brt.store,
                ds,
                dev_ids=brt.dev_ids,
                task_texts=brt.task_texts,
                task_embs=brt.task_embs,
                run_agent_fn=brt.run_agent,
                runtime_cfg=brt.runtime_cfg,
                mode=brt.mode,
                cache_dir=out_dir / "offline_cache",
            )
            ds_res[name] = evaluate_system(
                brt,
                system,
                brt.test_ids,
                concurrency=concurrency,
                runs=runs,
                base_seed=args.seed,
            )
        results[ds] = ds_res

    payload = {
        "mode": args.mode,
        "seed": args.seed,
        "temperature": float(rt.temperature),
        "benchmarks": results,
    }
    out_file = out_dir / "memory_baselines_summary.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"output": str(out_file), "datasets": list(results.keys())}, indent=2
        )
    )


if __name__ == "__main__":
    main()
