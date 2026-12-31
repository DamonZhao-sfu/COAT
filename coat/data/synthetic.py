from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from coat.grammar import lang as L
from coat.optimizer import space as PC
from coat.optimizer.structure_gp import plan_features
from coat.store.executor import execute_plan
from coat.store.pg_store import InMemoryTrajectoryStore, TrajectoryItem


@dataclass(frozen=True)
class BenchmarkProfile:
    name: str
    base_q: float
    base_tokens: float
    base_latency: float
    precision_weight: float
    step_limit: int


PROFILES = {
    "alfworld": BenchmarkProfile("alfworld", 0.69, 36000.0, 34.0, 0.45, 30),
    "scienceworld": BenchmarkProfile("scienceworld", 0.65, 58000.0, 44.0, 0.55, 30),
    "webshop": BenchmarkProfile("webshop", 0.25, 29000.0, 27.0, 0.85, 10),
}


class SmokeBenchmarkEnv:
    def __init__(
        self,
        dataset: str,
        *,
        n_train: int = 75,
        n_dev: int = 15,
        n_test: int = 10,
        emb_dim: int = 16,
        seed: int = 0,
    ):
        self.dataset = dataset
        self.profile = PROFILES[dataset]
        self.emb_dim = emb_dim
        self.rng = np.random.default_rng(seed + sum(ord(c) for c in dataset))
        self.train_ids = [f"{dataset}_train_{i:03d}" for i in range(n_train)]
        self.dev_ids = [f"{dataset}_dev_{i:03d}" for i in range(n_dev)]
        self.test_ids = [f"{dataset}_test_{i:03d}" for i in range(n_test)]
        self.all_ids = self.train_ids + self.dev_ids + self.test_ids
        self.task_embs: dict[str, np.ndarray] = {}
        self.task_meta: dict[str, dict] = {}
        self.task_texts: dict[str, str] = {}
        domains = ("circuit", "biology", "chemistry", "navigation")
        split_labels = (
            ["train"] * len(self.train_ids)
            + ["dev"] * len(self.dev_ids)
            + ["test"] * len(self.test_ids)
        )
        for idx, (tid, split_name) in enumerate(zip(self.all_ids, split_labels)):
            dom_idx = idx % len(domains)
            vec = self.rng.normal(0.0, 0.35, size=emb_dim)
            vec[dom_idx * 4 : (dom_idx + 1) * 4] += 1.4
            vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
            self.task_embs[tid] = vec
            difficulty = float(np.clip(0.2 + 0.7 * ((idx * 17) % 10) / 9.0, 0.1, 0.95))
            self.task_meta[tid] = {
                "domain": domains[dom_idx],
                "difficulty": difficulty,
                "idx": idx,
                "split": split_name,
            }
            self.task_texts[tid] = (
                f"{dataset} {domains[dom_idx]} task {idx} constraint precision step"
            )

        sessions = []
        for idx, tid in enumerate(self.train_ids):
            success = (idx % 4) != 0
            n_steps = int(6 + (idx % 12))
            sessions.append(
                TrajectoryItem(
                    item_id=idx + 1,
                    item_type="session",
                    task_id=idx + 1,
                    score=1.0,
                    success=success,
                    n_steps=n_steps,
                    final_score=95.0 if success else 20.0,
                    text=f"Trajectory for {self.task_texts[tid]} with actions and observations",
                    summary=f"Summary of {domains[idx % len(domains)]} procedure",
                    steps=[
                        {"action": f"step_{s}", "observation": f"obs_{s}"}
                        for s in range(min(n_steps, 6))
                    ],
                    embedding=self.task_embs[tid],
                )
            )
        adj: dict[int, list[tuple[int, float]]] = {}
        for i, s in enumerate(sessions):
            nbrs = []
            for offset in (1, 2, 4):
                j = (i + offset) % len(sessions)
                sim = float(np.dot(s.embedding, sessions[j].embedding))
                nbrs.append((sessions[j].item_id, max(sim, 0.1)))
            adj[s.item_id] = nbrs
        self.store = InMemoryTrajectoryStore(sessions, adj)
        self.store_task_ids = set(self.train_ids)

    def prepare_context(self, plan_config: dict | None, task_id: str) -> dict:
        meta = self.task_meta[task_id]
        emb = self.task_embs[task_id]
        if plan_config is None:
            return {
                "context": "",
                "retrieval_tokens": 0.0,
                "retrieval_ms": 0.0,
                "model": "Qwen/Qwen3.8-27B",
                "decoding_key": "temp=0.0,top_p=1.0",
            }
        ret = execute_plan(
            self.store,
            plan_config,
            query_text=self.task_texts[task_id],
            query_emb=emb,
            env=self.dataset,
            exclude_task_id=meta["idx"] + 1 if meta["split"] == "train" else None,
        )
        return {
            "context": ret.context,
            "retrieval_tokens": float(ret.retrieval_tokens),
            "retrieval_ms": float(ret.retrieval_ms),
            "model": "Qwen/Qwen3.8-27B",
            "decoding_key": "temp=0.0,top_p=1.0",
        }

    def run_agent(
        self,
        plan_config: dict | None,
        task_id: str,
        prepared: dict,
        *,
        seed: int | None = None,
    ) -> dict:
        meta = self.task_meta[task_id]
        diff = meta["difficulty"]
        dom = meta["domain"]
        bmeta = prepared.get("baseline_meta") if isinstance(prepared, dict) else None
        seed_tag = "" if seed is None else f":seed={seed}"
        key_obj = bmeta if (plan_config is None and bmeta is not None) else plan_config
        h_val = (
            int(
                hashlib.sha256(f"{task_id}:{key_obj}{seed_tag}".encode()).hexdigest()[:8],
                16,
            )
            / 0xFFFFFFFF
        )
        noise = (h_val - 0.5) * 0.04

        if plan_config is None and bmeta is None:
            q = float(np.clip(self.profile.base_q - 0.12 * diff + noise, 0.05, 0.99))
            tok = self.profile.base_tokens * (0.9 + 0.4 * diff)
            lat = self.profile.base_latency * (0.9 + 0.35 * diff)
            return {
                "task_id": task_id,
                "quality": q,
                "tokens": float(tok),
                "agent_tokens": float(tok),
                "retrieval_tokens": 0.0,
                "latency_s": float(lat),
                "agent_latency_s": float(lat),
                "retrieval_ms": 0.0,
                "steps": int(round(8 + 10 * diff)),
                "context": "",
                "model": prepared["model"],
                "decoding_key": prepared["decoding_key"],
            }

        if plan_config is None and bmeta is not None:
            has_graph = bool(bmeta.get("has_graph", False))
            has_rerank = bool(bmeta.get("has_rerank", False))
            has_neural_rerank = bool(bmeta.get("has_neural_rerank", False))
            has_filter = bool(bmeta.get("has_filter", False))
            has_insights = bool(bmeta.get("has_insights", False))
            has_compact = bool(bmeta.get("has_compact", False))
            n_llm = int(bmeta.get("n_llm", 0))
            k_val = float(bmeta.get("k", 3))
            q_gain = 0.09
            if has_insights:
                q_gain += 0.04
            if has_graph:
                q_gain += 0.05 * diff
            if has_rerank:
                q_gain += 0.06 * self.profile.precision_weight
            if has_neural_rerank:
                q_gain += 0.04
            if has_filter:
                q_gain += 0.03
            if has_compact and self.dataset == "webshop":
                q_gain += 0.05
            q = float(
                np.clip(self.profile.base_q + q_gain - 0.08 * diff + noise, 0.05, 0.99)
            )
            prompt_factor = (
                1.0 + 0.06 * k_val + (0.08 if has_graph and not has_rerank else 0.0)
            )
            if has_compact:
                prompt_factor *= 0.85
            step_factor = max(0.58, 1.15 - 0.55 * q)
            agent_tok = (
                self.profile.base_tokens
                * prompt_factor
                * step_factor
                * (0.85 + 0.45 * diff)
            )
            ret_tok = float(prepared["retrieval_tokens"]) + n_llm * 2200.0
            total_tok = agent_tok + ret_tok
            agent_lat = (
                self.profile.base_latency
                * step_factor
                * (0.85 + 0.4 * diff)
                * (1.0 + 0.03 * k_val)
            )
            ret_lat = (
                float(prepared["retrieval_ms"]) / 1000.0
                + n_llm * 2.5
                + (1.2 if has_graph else 0.0)
            )
            return {
                "task_id": task_id,
                "quality": q,
                "tokens": float(total_tok),
                "agent_tokens": float(agent_tok),
                "retrieval_tokens": float(ret_tok),
                "latency_s": float(agent_lat + ret_lat),
                "agent_latency_s": float(agent_lat),
                "retrieval_ms": float(prepared["retrieval_ms"]),
                "steps": max(2, int(round(self.profile.step_limit * 0.45 * step_factor))),
                "context": str(prepared["context"]),
                "model": prepared["model"],
                "decoding_key": prepared["decoding_key"],
            }

        plan = PC.plan_of(plan_config)
        feat = plan_features(plan)
        st = PC.stats(plan_config)
        impls = set(st["impls"])
        n_llm = st["llm"]
        has_graph = any(x.startswith("graph:") for x in impls)
        has_rerank = any(x.startswith("rerank:") for x in impls)
        has_colbert_or_cross = ("rerank:colbert" in impls) or ("rerank:cross" in impls)
        has_filter = any(x.startswith("filter:") for x in impls)
        has_compact = (
            ("map:compact" in impls)
            or ("map:actions" in impls)
            or ("map:step_window" in impls)
        )
        has_budget = st["inject"] == "inject:budget"
        k_val = float(st["params"].get("k", 5))
        budget_val = float(st["params"].get("budget", 8192))

        q_gain = 0.10
        if has_graph:
            q_gain += 0.06 * diff
        if has_rerank:
            q_gain += 0.08 * self.profile.precision_weight
        if has_colbert_or_cross:
            q_gain += 0.05
        if has_filter:
            q_gain += 0.04
        if has_compact and self.dataset == "webshop":
            q_gain += 0.10
        if dom == "biology" and st["branches"] == 2:
            q_gain += 0.05
        if dom == "chemistry" and feat[L.IMPLS.index(L.IMPL["vector:hnsw"])] > 0:
            q_gain += 0.03
        if k_val > 6 and not has_rerank:
            q_gain -= 0.07 * self.profile.precision_weight
        q = float(
            np.clip(self.profile.base_q + q_gain - 0.08 * diff + noise, 0.05, 0.99)
        )

        prompt_factor = (
            1.0 + 0.06 * k_val + (0.08 if has_graph and not has_rerank else 0.0)
        )
        if has_budget:
            prompt_factor *= min(1.0, budget_val / 12000.0) * 0.92
        if has_compact:
            prompt_factor *= 0.82
        step_factor = max(0.55, 1.15 - 0.55 * q)
        agent_tok = (
            self.profile.base_tokens
            * prompt_factor
            * step_factor
            * (0.85 + 0.45 * diff)
        )
        ret_tok = float(prepared["retrieval_tokens"]) + n_llm * 2200.0
        total_tok = agent_tok + ret_tok
        agent_lat = (
            self.profile.base_latency
            * step_factor
            * (0.85 + 0.4 * diff)
            * (1.0 + 0.03 * k_val)
        )
        ret_lat = (
            float(prepared["retrieval_ms"]) / 1000.0
            + n_llm * 2.5
            + (1.2 if has_graph else 0.0)
        )
        total_lat = agent_lat + ret_lat
        return {
            "task_id": task_id,
            "quality": q,
            "tokens": float(total_tok),
            "agent_tokens": float(agent_tok),
            "retrieval_tokens": float(ret_tok),
            "latency_s": float(total_lat),
            "agent_latency_s": float(agent_lat),
            "retrieval_ms": float(prepared["retrieval_ms"]),
            "steps": max(2, int(round(self.profile.step_limit * 0.45 * step_factor))),
            "context": str(prepared["context"]),
            "model": prepared["model"],
            "decoding_key": prepared["decoding_key"],
        }

    def evaluate_task(self, plan_config: dict | None, task_id: str) -> dict:
        prepared = self.prepare_context(plan_config, task_id)
        return self.run_agent(plan_config, task_id, prepared)
