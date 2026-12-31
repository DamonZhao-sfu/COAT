from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from coat.config import RuntimeConfig, load_json_config
from coat.data.synthetic import SmokeBenchmarkEnv
from coat.store.evaluator import LiveAgentEvaluator
from coat.store.pg_store import TriDBStore
from coat.vae.train import train_plan_vae


def resolve_vae_checkpoint(
    explicit_ckpt: Path | None,
    results_dir: Path,
    mode: str,
    *,
    fallback_dir: Path,
    target_dim: int = 32,
    seed: int = 0,
) -> Path:
    """Resolve Phase I Grammar VAE checkpoint cleanly.

    Explicitly prefers ``vae_d{target_dim}_*.pt`` (never lexicographic last) and raises
    FileNotFoundError in ``full`` mode if no trained checkpoint exists.
    """
    if explicit_ckpt is not None:
        if not explicit_ckpt.exists():
            raise FileNotFoundError(f"Specified VAE checkpoint not found: {explicit_ckpt}")
        return explicit_ckpt
    vae_root = results_dir / "phase1_vae"
    want_dim = 16 if mode == "smoke" else int(target_dim)
    if vae_root.exists():
        exact = sorted(vae_root.glob(f"vae_d{want_dim}_*.pt"))
        if exact:
            return exact[-1]
        if mode == "smoke":
            any_ck = sorted(vae_root.glob("vae_d*.pt"))
            if any_ck:
                return any_ck[-1]
    if mode == "full":
        raise FileNotFoundError(
            f"Missing Phase I d={want_dim} VAE checkpoint under {vae_root}. "
            "Run `bash scripts/train_vae.sh` first or pass `--vae-ckpt`."
        )
    vae_dir = fallback_dir / "vae_tmp"
    train_plan_vae(
        d=want_dim,
        n_train=48,
        n_val=16,
        epochs=1,
        batch_size=24,
        layers=1,
        d_model=32,
        heads=4,
        seed=seed,
        device="cpu",
        out_dir=vae_dir,
    )
    return vae_dir / f"vae_d{want_dim}_ep1.pt"


@dataclass
class BenchmarkRuntime:
    dataset: str
    train_ids: list[str]
    dev_ids: list[str]
    test_ids: list[str]
    task_embs: dict[str, np.ndarray]
    evaluate_task: Callable[[dict | None, str], dict]
    task_texts: dict[str, str] | None = None
    prepare_context: Callable[[dict | None, str], dict] | None = None
    run_agent: Callable[..., dict] | None = None
    store: object | None = None
    runtime_cfg: RuntimeConfig | None = None
    mode: str = "smoke"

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
    n_train_smoke: int = 75,
    n_dev_smoke: int = 15,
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
            task_texts=env.task_texts,
            prepare_context=env.prepare_context,
            run_agent=env.run_agent,
            store=env.store,
            runtime_cfg=runtime_cfg,
            mode="smoke",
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
        runtime_cfg,
        store,
        dataset,
        max_steps=int(bench_spec["step_limit"]),
        task_to_data_idx=splits.get("task_to_data_idx"),
    )

    def _prepare(cfg: dict | None, tid: str) -> dict:
        return evaluator.prepare_context(
            cfg, tid, str(texts.get(tid, tid)), task_embs[tid]
        )

    def _run_agent(
        _cfg: dict | None, tid: str, prepared: dict, *, seed: int | None = None
    ) -> dict:
        return evaluator.run_agent(tid, prepared, seed=seed)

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
        task_texts=texts,
        prepare_context=_prepare,
        run_agent=_run_agent,
        store=store,
        runtime_cfg=runtime_cfg,
        mode="full",
    )
