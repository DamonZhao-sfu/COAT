from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

from coat.config import load_json_config, load_runtime_config
from coat.data.synthetic import SmokeBenchmarkEnv


SPLIT_RATIOS = {"train": 0.75, "dev": 0.15, "test": 0.10}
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
            ds, n_train=75, n_dev=15, n_test=10, emb_dim=16, seed=seed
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
            "task_to_data_idx": {
                tid: idx
                for idx, tid in enumerate(env.train_ids + env.dev_ids + env.test_ids)
            },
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
    train_ratio: float = 0.75,
    dev_ratio: float = 0.15,
    seed: int = 0,
    *,
    dataset: str | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    if train_ratio <= 0.0 or dev_ratio <= 0.0 or train_ratio + dev_ratio >= 1.0:
        raise ValueError(
            f"invalid split ratios: train={train_ratio}, dev={dev_ratio}"
        )
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n_train: int | None = None
    n_dev: int | None = None
    if dataset is not None:
        bench_cfg = load_json_config("benchmarks.json")
        spec = bench_cfg.get(dataset)
        if spec and len(records) == int(spec["tasks"]):
            n_train = int(spec["train"])
            n_dev = int(spec["dev"])
    if n_train is None or n_dev is None:
        n_train = int(round(len(records) * train_ratio))
        n_dev = int(round(len(records) * dev_ratio))
    train = [records[int(i)] for i in idx[:n_train]]
    dev = [records[int(i)] for i in idx[n_train : n_train + n_dev]]
    test = [records[int(i)] for i in idx[n_train + n_dev :]]
    return train, dev, test


def _assign_splits(
    tasks: list[dict], seed: int = 0, *, dataset: str | None = None
) -> list[dict]:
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
        dataset=dataset,
    )
    for sp, group in (("train", train_t), ("dev", dev_t), ("test", test_t)):
        for t in group:
            normalized.append({**t, "split": sp, "held_out": sp != "train"})
    return normalized


def embed_texts_batch(
    texts: list[str],
    *,
    embed_url: str,
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
    batch_size: int = 64,
    timeout: float = 120.0,
) -> np.ndarray:
    """Call OpenAI-compatible embedding service (Qwen3-Embedding-0.6B) in batches."""
    if not texts:
        return np.zeros((0, 1024), dtype=np.float32)
    out: list[np.ndarray] = []
    endpoint = embed_url.rstrip("/") + "/embeddings"
    for i in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else "empty" for t in texts[i : i + batch_size]]
        payload = json.dumps({"model": embed_model, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = sorted(data["data"], key=lambda r: int(r["index"]))
        out.append(np.asarray([r["embedding"] for r in rows], dtype=np.float32))
    return np.vstack(out)


def _vec_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(v):.6f}" for v in vec.tolist()) + "]"


# Disjoint global integer ID ranges per (benchmark, entity_type) so multi-benchmark
# ingestion into one PostgreSQL database never collides on primary keys or edge_prop.
BENCHMARK_ID_BASE: dict[str, int] = {
    "alfworld": 0,
    "scienceworld": 100_000_000,
    "webshop": 200_000_000,
}
TASK_ID_OFFSET = 0
SESSION_ID_OFFSET = 1_000_000
STEP_ID_OFFSET = 10_000_000

EDGE_TYPE_TASK = 0
EDGE_TYPE_SESSION = 1
EDGE_TYPE_STEP = 2

_AGENTTRAJ_ALIASES: dict[str, tuple[str, ...]] = {
    "alfworld": ("alfworld_train", "alfworld"),
    "scienceworld": ("sciworld_train", "scienceworld_train", "scienceworld", "sciworld"),
    "webshop": ("webshop_train", "webshop"),
}


def _extract_item_data_idx(rec: dict, fallback: int) -> int:
    """Resolve AgentGym integer data_idx from explicit data_idx or AgentTraj-L item_id
    (e.g., 'alfworld_123', 'sciworld_45', 'webshop_99').
    """
    if rec.get("data_idx") is not None:
        return int(rec["data_idx"])
    for field in ("item_id", "id", "task_id"):
        raw = rec.get(field)
        if raw is None:
            continue
        if isinstance(raw, int):
            return raw
        s = str(raw).strip()
        if s.isdigit():
            return int(s)
        parts = s.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1])
    return fallback


def _is_agentgym_system_handshake(convs: list[dict]) -> bool:
    """Detect the 2-turn AgentGym/AgentTraj-L system-instruction handshake:
    turn 0 (human) = static environment instructions,
    turn 1 (gpt) = brief acknowledgement ('OK. I'll follow your instructions...') without Action.
    """
    if len(convs) < 3:
        return False
    r0 = str(convs[0].get("from", convs[0].get("role", ""))).lower()
    r1 = str(convs[1].get("from", convs[1].get("role", ""))).lower()
    r2 = str(convs[2].get("from", convs[2].get("role", ""))).lower()
    if r0 not in ("human", "user") or r1 not in ("gpt", "assistant") or r2 not in ("human", "user"):
        return False
    v1 = str(convs[1].get("value", convs[1].get("content", ""))).strip()
    v1_low = v1.lower()
    return ("action:" not in v1_low) and (
        v1_low.startswith("ok")
        or "follow your instructions" in v1_low
        or "understood" in v1_low
        or len(v1) <= 120
    )


def _parse_sharegpt_conversations(convs: list[dict]) -> tuple[str, list[dict]]:
    """Extract per-episode task description and (thought, action, observation) steps from
    Hugging Face AgentGym/AgentTraj-L ShareGPT-style conversation arrays, skipping the
    boilerplate 2-turn system-instruction handshake when present.
    """
    start_idx = 2 if _is_agentgym_system_handshake(convs) else 0
    task_desc = ""
    steps: list[dict] = []
    pending_thought = ""
    pending_action = ""
    for msg in convs[start_idx:]:
        role = str(msg.get("from", msg.get("role", ""))).lower()
        val = str(msg.get("value", msg.get("content", ""))).strip()
        if not val:
            continue
        if role in ("human", "user"):
            if not task_desc:
                task_desc = val
            elif pending_action or pending_thought:
                steps.append(
                    {
                        "thought": pending_thought,
                        "action": pending_action,
                        "observation": val,
                        "score": 0.0,
                    }
                )
                pending_thought = ""
                pending_action = ""
        elif role in ("gpt", "assistant"):
            thought, action = "", val
            if "Action:" in val:
                before, after = val.split("Action:", 1)
                thought = before.replace("Thought:", "").strip()
                action = after.strip()
            elif "Thought:" in val:
                thought = val.replace("Thought:", "").strip()
                action = val.splitlines()[-1].strip()
            pending_thought = thought
            pending_action = action
    if pending_action or pending_thought:
        steps.append(
            {
                "thought": pending_thought,
                "action": pending_action,
                "observation": "",
                "score": 0.0,
            }
        )
    return task_desc, steps


def normalize_raw_agenttraj(raw_root: Path, out_dir: Path, dataset: str) -> bool:
    """Convert raw AgentTraj-L JSON/JSONL dumps under data/raw/AgentTraj-L (including
    Hugging Face ShareGPT files alfworld_train.json, sciworld_train.json, webshop_train.json)
    into normalized tasks.jsonl, sessions.jsonl, and steps.jsonl with globally disjoint IDs.
    """
    aliases = _AGENTTRAJ_ALIASES.get(dataset, (f"{dataset}_train", dataset))
    candidates: list[Path] = []
    for subdir in ("AgentTraj-L", "agenttraj-l", ""):
        base_dir = raw_root / subdir if subdir else raw_root
        for alias in aliases:
            candidates.append(base_dir / f"{alias}.jsonl")
            candidates.append(base_dir / f"{alias}.json")
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".jsonl":
        raw_records = [
            json.loads(line)
            for line in src.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw_records = json.loads(src.read_text(encoding="utf-8"))

    bench_base = BENCHMARK_ID_BASE.get(dataset, abs(hash(dataset)) % 5 * 100_000_000 + 300_000_000)
    tasks_by_key: dict[str, dict] = {}
    sessions: list[dict] = []
    steps: list[dict] = []
    step_seq = 1
    for idx, rec in enumerate(raw_records, start=1):
        convs = rec.get("conversations")
        if isinstance(convs, list) and convs and not (rec.get("steps") or rec.get("trajectory")):
            parsed_task, traj_steps = _parse_sharegpt_conversations(convs)
        else:
            parsed_task = str(rec.get("task") or rec.get("description") or "")
            traj_steps = rec.get("steps") or rec.get("trajectory") or []

        raw_id = (
            rec.get("task_key")
            or rec.get("item_id")
            or rec.get("task_id")
            or rec.get("id")
            or f"{dataset}_{idx}"
        )
        tkey = f"{dataset}:{raw_id}" if not str(raw_id).startswith(f"{dataset}:") else str(raw_id)
        if tkey not in tasks_by_key:
            tasks_by_key[tkey] = {
                "id": bench_base + TASK_ID_OFFSET + len(tasks_by_key) + 1,
                "key": tkey,
                "env": dataset,
                "task_type": str(rec.get("task_type", "")),
                "topic": str(rec.get("topic", "")),
                "description": parsed_task,
                "data_idx": _extract_item_data_idx(rec, len(tasks_by_key)),
            }
        tid = tasks_by_key[tkey]["id"]
        sid = bench_base + SESSION_ID_OFFSET + idx
        reward = float(rec.get("final_score", rec.get("reward", 1.0 if convs else 0.0)))
        sessions.append(
            {
                "id": sid,
                "key": str(rec.get("session_key") or f"{tkey}_s{idx}"),
                "task_id": tid,
                "source": str(rec.get("source", "agenttraj-l")),
                "n_steps": len(traj_steps),
                "success": bool(rec.get("success", reward > 0.0)),
                "final_score": reward,
                "summary": str(rec.get("summary") or parsed_task[:240]),
            }
        )
        for ord_i, st in enumerate(traj_steps):
            act_txt = str(st.get("action", ""))
            steps.append(
                {
                    "id": bench_base + STEP_ID_OFFSET + step_seq,
                    "session_id": sid,
                    "ord": ord_i,
                    "thought": str(st.get("thought", "")),
                    "action": act_txt,
                    "verb": act_txt.split()[0] if act_txt.strip() else "",
                    "observation": str(st.get("observation", "")),
                    "score": float(st.get("score", 0.0)),
                }
            )
            step_seq += 1

    (out_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t) for t in tasks_by_key.values()) + "\n", encoding="utf-8"
    )
    (out_dir / "sessions.jsonl").write_text(
        "\n".join(json.dumps(s) for s in sessions) + "\n", encoding="utf-8"
    )
    (out_dir / "steps.jsonl").write_text(
        "\n".join(json.dumps(st) for st in steps) + "\n", encoding="utf-8"
    )
    return True


def ingest_jsonl_to_postgres(
    dsn: str,
    tasks_jsonl: Path,
    sessions_jsonl: Path,
    schema_sql: Path,
    *,
    seed: int = 0,
    dataset: str | None = None,
    embed_url: str = "",
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
) -> dict:
    import psycopg

    raw_tasks = [
        json.loads(line)
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = _assign_splits(raw_tasks, seed=seed, dataset=dataset)
    sessions = [
        json.loads(line)
        for line in sessions_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_task_ids = {int(t["id"]) for t in tasks if t["split"] == "train"}
    dev_task_ids = {int(t["id"]) for t in tasks if t["split"] == "dev"}
    test_task_ids = {int(t["id"]) for t in tasks if t["split"] == "test"}

    task_embs = None
    if embed_url:
        task_embs = embed_texts_batch(
            [str(t.get("description", "")) for t in tasks],
            embed_url=embed_url,
            embed_model=embed_model,
        )

    sessions_loaded = 0
    sessions_skipped_non_train = 0
    steps_loaded = 0
    edges_loaded = 0
    loaded_session_ids: set[int] = set()
    loaded_step_ids: set[int] = set()
    train_steps: list[dict] = []
    step_embs = None
    steps_jsonl = tasks_jsonl.parent / "steps.jsonl"
    edges_jsonl = tasks_jsonl.parent / "edges.jsonl"

    train_sessions = [s for s in sessions if int(s["task_id"]) in train_task_ids]
    sess_embs = None
    if embed_url and train_sessions:
        sess_embs = embed_texts_batch(
            [str(s.get("summary", "")) for s in train_sessions],
            embed_url=embed_url,
            embed_model=embed_model,
        )

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(schema_sql.read_text(encoding="utf-8"))
        for idx, t in enumerate(tasks):
            split_name = str(t["split"]).lower()
            held_out = split_name != "train"
            vec_lit = _vec_literal(task_embs[idx]) if task_embs is not None else None
            cur.execute(
                """
                INSERT INTO task (id, key, env, split, task_type, topic, description, held_out, emb, emb_ivf)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::vector)
                ON CONFLICT (id) DO UPDATE SET
                    split = EXCLUDED.split,
                    held_out = EXCLUDED.held_out,
                    emb = EXCLUDED.emb,
                    emb_ivf = EXCLUDED.emb_ivf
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
                    vec_lit,
                    vec_lit,
                ),
            )
        sess_idx = 0
        for s in sessions:
            tid = int(s["task_id"])
            if tid not in train_task_ids:
                sessions_skipped_non_train += 1
                continue
            vec_lit = _vec_literal(sess_embs[sess_idx]) if sess_embs is not None else None
            sess_idx += 1
            cur.execute(
                """
                INSERT INTO session (id, key, task_id, source, n_steps, success, final_score, summary, emb, emb_ivf)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::vector)
                ON CONFLICT (id) DO UPDATE SET emb = EXCLUDED.emb, emb_ivf = EXCLUDED.emb_ivf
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
                    vec_lit,
                    vec_lit,
                ),
            )
            loaded_session_ids.add(int(s["id"]))
            sessions_loaded += 1
        if steps_jsonl.exists():
            raw_steps = [
                json.loads(line)
                for line in steps_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_steps = [st for st in raw_steps if int(st["session_id"]) in loaded_session_ids]
            step_embs = None
            if embed_url and train_steps:
                step_embs = embed_texts_batch(
                    [f"{st.get('action', '')} {st.get('observation', '')}" for st in train_steps],
                    embed_url=embed_url,
                    embed_model=embed_model,
                )
            for st_i, st in enumerate(train_steps):
                vec_lit = _vec_literal(step_embs[st_i]) if step_embs is not None else None
                cur.execute(
                    """
                    INSERT INTO step (id, session_id, ord, thought, action, verb, observation, score, emb, emb_ivf)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::vector)
                    ON CONFLICT (id) DO UPDATE SET emb = EXCLUDED.emb, emb_ivf = EXCLUDED.emb_ivf
                    """,
                    (
                        int(st["id"]),
                        int(st["session_id"]),
                        int(st.get("ord", 0)),
                        st.get("thought"),
                        st.get("action"),
                        st.get("verb"),
                        st.get("observation"),
                        float(st.get("score", 0.0)),
                        vec_lit,
                        vec_lit,
                    ),
                )
                loaded_step_ids.add(int(st["id"]))
                steps_loaded += 1
        valid_train_nodes = train_task_ids | loaded_session_ids | loaded_step_ids
        if edges_jsonl.exists():
            for line in edges_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ed = json.loads(line)
                src_id, dst_id = int(ed["src"]), int(ed["dst"])
                # Strictly enforce TRAIN-only endpoints in graph store
                if src_id not in valid_train_nodes or dst_id not in valid_train_nodes:
                    continue
                cur.execute(
                    """
                    INSERT INTO edge_prop (src, dst, edge_type, ordinal, weight, provenance)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (src, dst, edge_type) DO NOTHING
                    """,
                    (
                        src_id,
                        dst_id,
                        int(ed.get("edge_type", 0)),
                        ed.get("ordinal"),
                        float(ed.get("weight", 1.0)),
                        ed.get("provenance"),
                    ),
                )
                edges_loaded += 1
        elif task_embs is not None:
            # Build typed k-NN similarity edges separately for TRAIN tasks (edge_type=0),
            # sessions (edge_type=1), and steps (edge_type=2) so graph_expand never mixes tables.
            def _insert_knn_edges(ids_list: list[int], embs_mat: np.ndarray, etype: int, k_max: int = 8) -> int:
                if len(ids_list) <= 1:
                    return 0
                norms = np.linalg.norm(embs_mat, axis=1, keepdims=True)
                normed = embs_mat / np.maximum(norms, 1e-8)
                sims = normed @ normed.T
                k_nbr = min(k_max, len(ids_list) - 1)
                cnt = 0
                for i, src_node in enumerate(ids_list):
                    order = np.argsort(-sims[i])
                    added = 0
                    for j in order:
                        if int(j) == i:
                            continue
                        cur.execute(
                            """
                            INSERT INTO edge_prop (src, dst, edge_type, ordinal, weight, provenance)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (src, dst, edge_type) DO NOTHING
                            """,
                            (
                                int(src_node),
                                int(ids_list[int(j)]),
                                etype,
                                added,
                                float(sims[i, int(j)]),
                                "cosine_knn",
                            ),
                        )
                        cnt += 1
                        added += 1
                        if added >= k_nbr:
                            break
                return cnt

            train_t_idx = [i for i, t in enumerate(tasks) if t["split"] == "train"]
            if train_t_idx:
                edges_loaded += _insert_knn_edges(
                    [int(tasks[i]["id"]) for i in train_t_idx],
                    task_embs[train_t_idx],
                    EDGE_TYPE_TASK,
                )
            if sess_embs is not None and len(train_sessions) > 1:
                edges_loaded += _insert_knn_edges(
                    [int(s["id"]) for s in train_sessions],
                    sess_embs,
                    EDGE_TYPE_SESSION,
                )
            if train_steps:
                # Temporal intra-session step edges (edge_type=2)
                by_sess_steps: dict[int, list[dict]] = {}
                for st in train_steps:
                    by_sess_steps.setdefault(int(st["session_id"]), []).append(st)
                for s_steps in by_sess_steps.values():
                    s_steps.sort(key=lambda x: int(x.get("ord", 0)))
                    for a, b in zip(s_steps, s_steps[1:]):
                        cur.execute(
                            """
                            INSERT INTO edge_prop (src, dst, edge_type, ordinal, weight, provenance)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (src, dst, edge_type) DO NOTHING
                            """,
                            (int(a["id"]), int(b["id"]), EDGE_TYPE_STEP, 0, 1.0, "temporal"),
                        )
                        edges_loaded += 1
                if step_embs is not None and 1 < len(train_steps) <= 8192:
                    edges_loaded += _insert_knn_edges(
                        [int(st["id"]) for st in train_steps],
                        step_embs,
                        EDGE_TYPE_STEP,
                        k_max=4,
                    )

        # Build or reindex IVFFlat indexes AFTER bulk data insertion so k-means centroids are valid.
        if task_embs is not None:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS task_ivf_idx ON task USING ivfflat (emb_ivf vector_cosine_ops) WITH (lists = 100)"
            )
            cur.execute("REINDEX INDEX task_ivf_idx")
        if sess_embs is not None:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS session_ivf_idx ON session USING ivfflat (emb_ivf vector_cosine_ops) WITH (lists = 100)"
            )
            cur.execute("REINDEX INDEX session_ivf_idx")
        if step_embs is not None:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS step_ivf_idx ON step USING ivfflat (emb_ivf vector_cosine_ops) WITH (lists = 100)"
            )
            cur.execute("REINDEX INDEX step_ivf_idx")
        conn.commit()

    ds_dir = tasks_jsonl.parent.parent
    splits_out = ds_dir / "splits.json"
    split_payload = {
        "split_ratios": SPLIT_RATIOS,
        "split_roles": SPLIT_ROLES,
        "train_ids": [str(t["key"]) for t in tasks if t["split"] == "train"],
        "dev_ids": [str(t["key"]) for t in tasks if t["split"] == "dev"],
        "test_ids": [str(t["key"]) for t in tasks if t["split"] == "test"],
        "task_to_data_idx": {
            str(t["key"]): int(t.get("data_idx", idx))
            for idx, t in enumerate(tasks)
        },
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

    if task_embs is not None:
        train_idx = [i for i, t in enumerate(tasks) if t["split"] == "train"]
        dev_idx = [i for i, t in enumerate(tasks) if t["split"] == "dev"]
        test_idx = [i for i, t in enumerate(tasks) if t["split"] == "test"]
        np.savez_compressed(
            ds_dir / "embeddings.npz",
            train=task_embs[train_idx],
            dev=task_embs[dev_idx],
            test=task_embs[test_idx],
        )

    return {
        "tasks_loaded": len(tasks),
        "train_tasks": len(train_task_ids),
        "dev_tasks": len(dev_task_ids),
        "test_tasks": len(test_task_ids),
        "sessions_loaded": sessions_loaded,
        "sessions_skipped_non_train": sessions_skipped_non_train,
        "steps_loaded": steps_loaded,
        "edges_loaded": edges_loaded,
        "embeddings_computed": task_embs is not None,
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
    missing = []
    for ds in args.datasets:
        norm_dir = data_dir / ds / "normalized"
        tasks_file = norm_dir / "tasks.jsonl"
        sessions_file = norm_dir / "sessions.jsonl"
        if not tasks_file.exists() or not sessions_file.exists():
            normalize_raw_agenttraj(data_dir / "raw", norm_dir, ds)
        if not tasks_file.exists() or not sessions_file.exists():
            missing.append(ds)
            report[ds] = {
                "status": "missing_raw_jsonl",
                "expected": str(norm_dir),
                "spec": bench_cfg[ds],
            }
            continue
        report[ds] = ingest_jsonl_to_postgres(
            cfg.db_dsn,
            tasks_file,
            sessions_file,
            schema_sql,
            seed=args.seed,
            dataset=ds,
            embed_url=cfg.embed_url,
            embed_model=cfg.embed_model,
        )
    print(json.dumps({"mode": "full", "benchmarks": report}, indent=2))
    if missing:
        print(
            f"ERROR: Missing raw/normalized datasets for full mode: {', '.join(missing)}. "
            "Run scripts/prepare_data.sh --full or place normalized JSONL files under data/<ds>/normalized/.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
