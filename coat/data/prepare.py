from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import load_json_config, load_runtime_config
from coat.data.synthetic import SmokeBenchmarkEnv


def prepare_smoke_fixtures(data_dir: Path, datasets: list[str], seed: int = 0) -> dict:
    smoke_root = data_dir / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in datasets:
        env = SmokeBenchmarkEnv(ds, n_train=40, n_test=20, emb_dim=16, seed=seed)
        ds_dir = smoke_root / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        splits = {"dataset": ds, "train_ids": env.train_ids, "test_ids": env.test_ids}
        (ds_dir / "splits.json").write_text(
            json.dumps(splits, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            ds_dir / "embeddings.npz",
            train=np.vstack([env.task_embs[t] for t in env.train_ids]),
            test=np.vstack([env.task_embs[t] for t in env.test_ids]),
        )
        summary[ds] = {
            "train": len(env.train_ids),
            "test": len(env.test_ids),
            "path": str(ds_dir),
        }
    (smoke_root / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def split_train_test(
    records: list[dict], train_ratio: float = 0.8, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    cut = int(round(len(records) * train_ratio))
    train = [records[int(i)] for i in idx[:cut]]
    test = [records[int(i)] for i in idx[cut:]]
    return train, test


def ingest_jsonl_to_postgres(
    dsn: str, tasks_jsonl: Path, sessions_jsonl: Path, schema_sql: Path
) -> dict:
    import psycopg

    tasks = [
        json.loads(line)
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sessions = [
        json.loads(line)
        for line in sessions_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(schema_sql.read_text(encoding="utf-8"))
        for t in tasks:
            cur.execute(
                """
                INSERT INTO task (id, key, env, split, task_type, topic, description, held_out)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    int(t["id"]),
                    str(t["key"]),
                    str(t["env"]),
                    t.get("split"),
                    t.get("task_type"),
                    t.get("topic"),
                    t.get("description"),
                    bool(t.get("held_out", False)),
                ),
            )
        for s in sessions:
            cur.execute(
                """
                INSERT INTO session (id, key, task_id, source, n_steps, success, final_score, summary)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    int(s["id"]),
                    str(s["key"]),
                    int(s["task_id"]),
                    str(s.get("source", "train")),
                    int(s.get("n_steps", 0)),
                    bool(s.get("success", False)),
                    float(s.get("final_score", 0.0)),
                    str(s.get("summary", "")),
                ),
            )
        conn.commit()
    return {"tasks_loaded": len(tasks), "sessions_loaded": len(sessions)}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Prepare benchmark datasets and trajectory store."
    )
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument(
        "--datasets", nargs="+", default=["alfworld", "scienceworld", "webshop"]
    )
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_runtime_config()
    data_dir = args.data_dir or cfg.data_dir
    if args.mode == "smoke":
        res = prepare_smoke_fixtures(data_dir, args.datasets, seed=args.seed)
        print(json.dumps({"mode": "smoke", "benchmarks": res}, indent=2))
        return

    bench_cfg = load_json_config("benchmarks.json")
    schema_sql = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
    report = {}
    for ds in args.datasets:
        tasks_file = data_dir / ds / "normalized" / "tasks.jsonl"
        sessions_file = data_dir / ds / "normalized" / "sessions.jsonl"
        if not tasks_file.exists() or not sessions_file.exists():
            report[ds] = {
                "status": "missing_raw_jsonl",
                "expected": str(tasks_file.parent),
                "spec": bench_cfg[ds],
            }
            continue
        report[ds] = ingest_jsonl_to_postgres(
            cfg.db_dsn, tasks_file, sessions_file, schema_sql
        )
    print(json.dumps({"mode": "full", "benchmarks": report}, indent=2))


if __name__ == "__main__":
    main()
