from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coat.config import load_json_config, load_runtime_config
from coat.data.synthetic import SmokeBenchmarkEnv


SPLIT_RATIOS = {"train": 0.7, "dev": 0.2, "test": 0.1}
SPLIT_ROLES = {
    "train": "experience_store",
    "dev": "offline_exploration_and_router_calibration",
    "test": "held_out_online_evaluation",
}
VALID_SPLITS = ("train", "dev", "test")


def prepare_smoke_fixtures(data_dir: Path, datasets: list[str], seed: int = 0) -> dict:
    smoke_root = data_dir / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in datasets:
        env = SmokeBenchmarkEnv(
            ds, n_train=70, n_dev=20, n_test=10, emb_dim=16, seed=seed
        )
        ds_dir = smoke_root / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        splits = {
            "dataset": ds,
            "split_ratios": SPLIT_RATIOS,
            "split_roles": SPLIT_ROLES,
            "train_ids": env.train_ids,
            "dev_ids": env.dev_ids,
            "test_ids": env.test_ids,
        }
        (ds_dir / "splits.json").write_text(
            json.dumps(splits, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            ds_dir / "embeddings.npz",
            train=np.vstack([env.task_embs[t] for t in env.train_ids]),
            dev=np.vstack([env.task_embs[t] for t in env.dev_ids]),
            test=np.vstack([env.task_embs[t] for t in env.test_ids]),
        )
        summary[ds] = {
            "train": len(env.train_ids),
            "dev": len(env.dev_ids),
            "test": len(env.test_ids),
            "path": str(ds_dir),
        }
    (smoke_root / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def split_train_dev_test(
    records: list[dict],
    train_ratio: float = 0.7,
    dev_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[dict], list[dict], list[dict]]:
    if train_ratio <= 0.0 or dev_ratio <= 0.0 or train_ratio + dev_ratio >= 1.0:
        raise ValueError(
            f"invalid split ratios: train={train_ratio}, dev={dev_ratio}"
        )
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n_train = int(round(len(records) * train_ratio))
    n_dev = int(round(len(records) * dev_ratio))
    train = [records[int(i)] for i in idx[:n_train]]
    dev = [records[int(i)] for i in idx[n_train : n_train + n_dev]]
    test = [records[int(i)] for i in idx[n_train + n_dev :]]
    return train, dev, test


def _assign_splits(tasks: list[dict], seed: int = 0) -> list[dict]:
    normalized = []
    if tasks and all(
        str(t.get("split", "")).lower() in VALID_SPLITS for t in tasks
    ):
        for t in tasks:
            sp = str(t["split"]).lower()
            normalized.append({**t, "split": sp, "held_out": sp != "train"})
        return normalized
    train_t, dev_t, test_t = split_train_dev_test(
        tasks,
        train_ratio=SPLIT_RATIOS["train"],
        dev_ratio=SPLIT_RATIOS["dev"],
        seed=seed,
    )
    for sp, group in (("train", train_t), ("dev", dev_t), ("test", test_t)):
        for t in group:
            normalized.append({**t, "split": sp, "held_out": sp != "train"})
    return normalized


def ingest_jsonl_to_postgres(
    dsn: str,
    tasks_jsonl: Path,
    sessions_jsonl: Path,
    schema_sql: Path,
    *,
    seed: int = 0,
) -> dict:
    import psycopg

    raw_tasks = [
        json.loads(line)
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = _assign_splits(raw_tasks, seed=seed)
    sessions = [
        json.loads(line)
        for line in sessions_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_task_ids = {int(t["id"]) for t in tasks if t["split"] == "train"}
    dev_task_ids = {int(t["id"]) for t in tasks if t["split"] == "dev"}
    test_task_ids = {int(t["id"]) for t in tasks if t["split"] == "test"}

    sessions_loaded = 0
    sessions_skipped_non_train = 0
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(schema_sql.read_text(encoding="utf-8"))
        for t in tasks:
            split_name = str(t["split"]).lower()
            held_out = split_name != "train"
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
                    split_name,
                    t.get("task_type"),
                    t.get("topic"),
                    t.get("description"),
                    held_out,
                ),
            )
        for s in sessions:
            tid = int(s["task_id"])
            if tid not in train_task_ids:
                sessions_skipped_non_train += 1
                continue
            cur.execute(
                """
                INSERT INTO session (id, key, task_id, source, n_steps, success, final_score, summary)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    int(s["id"]),
                    str(s["key"]),
                    tid,
                    str(s.get("source", "train")),
                    int(s.get("n_steps", 0)),
                    bool(s.get("success", False)),
                    float(s.get("final_score", 0.0)),
                    str(s.get("summary", "")),
                ),
            )
            sessions_loaded += 1
        conn.commit()

    splits_out = tasks_jsonl.parent.parent / "splits.json"
    split_payload = {
        "split_ratios": SPLIT_RATIOS,
        "split_roles": SPLIT_ROLES,
        "train_ids": [str(t["key"]) for t in tasks if t["split"] == "train"],
        "dev_ids": [str(t["key"]) for t in tasks if t["split"] == "dev"],
        "test_ids": [str(t["key"]) for t in tasks if t["split"] == "test"],
        "train_texts": {
            str(t["key"]): str(t.get("description", ""))
            for t in tasks
            if t["split"] == "train"
        },
        "dev_texts": {
            str(t["key"]): str(t.get("description", ""))
            for t in tasks
            if t["split"] == "dev"
        },
        "test_texts": {
            str(t["key"]): str(t.get("description", ""))
            for t in tasks
            if t["split"] == "test"
        },
    }
    splits_out.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    return {
        "tasks_loaded": len(tasks),
        "train_tasks": len(train_task_ids),
        "dev_tasks": len(dev_task_ids),
        "test_tasks": len(test_task_ids),
        "sessions_loaded": sessions_loaded,
        "sessions_skipped_non_train": sessions_skipped_non_train,
        "splits_file": str(splits_out),
    }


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
            cfg.db_dsn, tasks_file, sessions_file, schema_sql, seed=args.seed
        )
    print(json.dumps({"mode": "full", "benchmarks": report}, indent=2))


if __name__ == "__main__":
    main()
