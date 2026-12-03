from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

from coat.config import RuntimeConfig
from coat.store.executor import execute_plan


def _post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LiveAgentEvaluator:
    def __init__(
        self, runtime_cfg: RuntimeConfig, store, dataset: str, max_steps: int = 30
    ):
        self.cfg = runtime_cfg
        self.store = store
        self.dataset = dataset
        self.max_steps = max_steps
        self.env_url = {
            "alfworld": runtime_cfg.alfworld_env_url,
            "scienceworld": runtime_cfg.scienceworld_env_url,
            "webshop": runtime_cfg.webshop_env_url,
        }[dataset]

    def evaluate_task(
        self,
        plan_config: dict | None,
        task_id: str,
        query_text: str,
        query_emb: np.ndarray,
    ) -> dict:
        t0 = time.perf_counter()
        if plan_config is not None:
            ret = execute_plan(
                self.store,
                plan_config,
                query_text=query_text,
                query_emb=query_emb,
                env=self.dataset,
                colbert_url=self.cfg.colbert_url,
                rerank_url=self.cfg.rerank_url,
            )
            context = ret.context
            ret_tokens = ret.retrieval_tokens
            ret_ms = ret.retrieval_ms
        else:
            context = ""
            ret_tokens = 0
            ret_ms = 0.0

        env_session = _post_json(f"{self.env_url.rstrip('/')}/create", {})
        env_idx = env_session["id"]
        reset = _post_json(
            f"{self.env_url.rstrip('/')}/reset",
            {"id": env_idx, "data_idx": int(task_id.split("_")[-1])},
        )
        obs_text = str(reset.get("observation", ""))
        messages = [
            {
                "role": "system",
                "content": "Solve the interactive task step by step.\n" + context,
            },
            {"role": "user", "content": obs_text},
        ]
        agent_tokens = 0
        reward = 0.0
        steps = 0
        try:
            for _ in range(self.max_steps):
                steps += 1
                chat = _post_json(
                    f"{self.cfg.vllm_url.rstrip('/')}/chat/completions",
                    {
                        "model": self.cfg.agent_model,
                        "messages": messages,
                        "temperature": 0.0,
                        "max_tokens": 512,
                    },
                )
                reply = chat["choices"][0]["message"]["content"]
                usage = chat.get("usage") or {}
                agent_tokens += int(usage.get("total_tokens", 0))
                messages.append({"role": "assistant", "content": reply})
                step_resp = _post_json(
                    f"{self.env_url.rstrip('/')}/step", {"id": env_idx, "action": reply}
                )
                reward = float(step_resp.get("reward", 0.0))
                if step_resp.get("done"):
                    break
                messages.append(
                    {"role": "user", "content": str(step_resp.get("observation", ""))}
                )
        finally:
            try:
                _post_json(f"{self.env_url.rstrip('/')}/close", {"id": env_idx})
            except Exception:
                pass
        latency_s = time.perf_counter() - t0
        return {
            "task_id": task_id,
            "quality": reward,
            "tokens": float(agent_tokens + ret_tokens),
            "agent_tokens": float(agent_tokens),
            "retrieval_tokens": float(ret_tokens),
            "latency_s": latency_s,
            "agent_latency_s": max(latency_s - ret_ms / 1000.0, 0.0),
            "retrieval_ms": ret_ms,
            "steps": steps,
            "context": context,
        }
