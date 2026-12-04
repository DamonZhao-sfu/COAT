from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from coat.config import RuntimeConfig, load_json_config
from coat.data.synthetic import SmokeBenchmarkEnv
from coat.store.evaluator import LiveAgentEvaluator
from coat.store.pg_store import TriDBStore


@dataclass
class BenchmarkRuntime:
    dataset: str
    train_ids: list[str]
    dev_ids: list[str]
    test_ids: list[str]
    task_embs: dict[str, np.ndarray]
    evaluate_task: Callable[[dict | None, str], dict]

    def split_sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train_ids),
            "dev": len(self.dev_ids),
            "test": len(self.test_ids),
        }


def _validate_disjoint_splits(
    train_ids: list[str], dev_ids: list[str], test_ids: list[str]
) -> None:
    s_tr, s_dev, s_te = set(train_ids), set(dev_ids), set(test_ids)
    if s_tr & s_dev:
        raise ValueError("TRAIN and DEV splits must be disjoint")
    if s_tr & s_te:
        raise ValueError("TRAIN and TEST splits must be disjoint")
    if s_dev & s_te:
        raise ValueError("DEV and TEST splits must be disjoint")


def load_benchmark_runtime(
    dataset: str,
    mode: str,
    runtime_cfg: RuntimeConfig,
    *,
    n_train_smoke: int = 70,
    n_dev_smoke: int = 20,
    n_test_smoke: int = 10,
    seed: int = 0,
) -> BenchmarkRuntime:
    if mode == "smoke":
        env = SmokeBenchmarkEnv(
            dataset,
            n_train=n_train_smoke,
            n_dev=n_dev_smoke,
            n_test=n_test_smoke,
            seed=seed,
        )
        _validate_disjoint_splits(env.train_ids, env.dev_ids, env.test_ids)
        return BenchmarkRuntime(
            dataset=dataset,
            train_ids=env.train_ids,
            dev_ids=env.dev_ids,
            test_ids=env.test_ids,
            task_embs=env.task_embs,
            evaluate_task=env.evaluate_task,
        )

    bench_spec = load_json_config("benchmarks.json")[dataset]
    ds_dir = runtime_cfg.data_dir / dataset
    splits = json.loads((ds_dir / "splits.json").read_text(encoding="utf-8"))
    train_ids = list(splits["train_ids"])
    dev_ids = list(splits["dev_ids"])
    test_ids = list(splits["test_ids"])
    _validate_disjoint_splits(train_ids, dev_ids, test_ids)
    emb_npz = np.load(ds_dir / "embeddings.npz")
    task_embs: dict[str, np.ndarray] = {}
    if "train" in emb_npz:
        for tid, vec in zip(train_ids, emb_npz["train"]):
            task_embs[tid] = np.asarray(vec, dtype=float)
    for tid, vec in zip(dev_ids, emb_npz["dev"]):
        task_embs[tid] = np.asarray(vec, dtype=float)
    for tid, vec in zip(test_ids, emb_npz["test"]):
        task_embs[tid] = np.asarray(vec, dtype=float)
    texts = {
        **splits.get("train_texts", {}),
        **splits.get("dev_texts", {}),
        **splits.get("test_texts", {}),
    }
    store = TriDBStore(runtime_cfg.db_dsn)
    evaluator = LiveAgentEvaluator(
        runtime_cfg, store, dataset, max_steps=int(bench_spec["step_limit"])
    )

    def _eval(cfg: dict | None, tid: str) -> dict:
        return evaluator.evaluate_task(
            cfg, tid, str(texts.get(tid, tid)), task_embs[tid]
        )

    return BenchmarkRuntime(
        dataset=dataset,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        task_embs=task_embs,
        evaluate_task=_eval,
    )
