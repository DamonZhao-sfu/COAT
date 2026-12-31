from __future__ import annotations

import json
import re
import time
import urllib.request

import numpy as np

from coat.config import RuntimeConfig
from coat.store.executor import execute_plan


def _post_json(
    url: str, payload: dict, timeout: float = 60.0, api_key: str = ""
) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_react_action(reply: str) -> str:
    """Extract the final ReAct action from an LLM turn without crashing on empty tails
    or splitting on quoted 'Action:' strings inside a Thought block.
    """
    text = str(reply or "").strip()
    if not text:
        return ""
    if "Action:" in text:
        tail = text.rsplit("Action:", 1)[-1].strip()
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if lines:
            return lines[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_reward(dataset: str, raw_reward: float) -> float:
    """Normalize environment reward to [0, 1] (Table 2: ScienceWorld uses Score/100)."""
    val = float(raw_reward)
    if dataset == "scienceworld":
        if val < 0.0:
            return 0.0
        if val > 1.0:
            val = val / 100.0
    return float(min(max(val, 0.0), 1.0))


class LiveAgentEvaluator:
    def __init__(
        self,
        runtime_cfg: RuntimeConfig,
        store,
        dataset: str,
        max_steps: int = 30,
        task_to_data_idx: dict[str, int] | None = None,
    ):
        self.cfg = runtime_cfg
        self.store = store
        self.dataset = dataset
        self.max_steps = max_steps
        self.task_to_data_idx = dict(task_to_data_idx or {})
        self.env_url = {
            "alfworld": runtime_cfg.alfworld_env_url,
            "scienceworld": runtime_cfg.scienceworld_env_url,
            "webshop": runtime_cfg.webshop_env_url,
        }[dataset]

    def prepare_context(
        self,
        plan_config: dict | None,
        task_id: str,
        query_text: str,
        query_emb: np.ndarray,
    ) -> dict:
        if plan_config is not None:
            ret = execute_plan(
                self.store,
                plan_config,
                query_text=query_text,
                query_emb=query_emb,
                env=self.dataset,
                colbert_url=self.cfg.colbert_url,
                colbert_model=self.cfg.colbert_model,
                rerank_url=self.cfg.rerank_url,
                rerank_model=self.cfg.rerank_model,
                embed_url=self.cfg.embed_url,
                embed_model=self.cfg.embed_model,
                vllm_url=self.cfg.vllm_url,
                llm_model=self.cfg.agent_model,
                api_key=self.cfg.agent_api_key,
            )
            return {
                "context": ret.context,
                "retrieval_tokens": float(ret.retrieval_tokens),
                "retrieval_ms": float(ret.retrieval_ms),
                "model": self.cfg.agent_model,
                "decoding_key": f"temp={self.cfg.temperature},top_p={self.cfg.top_p}",
            }
        return {
            "context": "",
            "retrieval_tokens": 0.0,
            "retrieval_ms": 0.0,
            "model": self.cfg.agent_model,
            "decoding_key": f"temp={self.cfg.temperature},top_p={self.cfg.top_p}",
        }

    def _resolve_data_idx(self, task_id: str) -> int:
        if task_id in self.task_to_data_idx:
            return int(self.task_to_data_idx[task_id])
        nums = re.findall(r"\d+", str(task_id))
        if nums:
            return int(nums[-1])
        raise ValueError(
            f"Cannot map task_id={task_id!r} to AgentGym data_idx; pass task_to_data_idx in splits.json"
        )

    def run_agent(
        self, task_id: str, prepared: dict, *, seed: int | None = None
    ) -> dict:
        t0 = time.perf_counter()
        context = str(prepared["context"])
        ret_tokens = float(prepared["retrieval_tokens"])
        ret_ms = float(prepared["retrieval_ms"])

        env_session = _post_json(f"{self.env_url.rstrip('/')}/create", {})
        env_idx = env_session["id"]
        data_idx = self._resolve_data_idx(task_id)
        reset = _post_json(
            f"{self.env_url.rstrip('/')}/reset",
            {"id": env_idx, "data_idx": data_idx},
        )
        obs_text = str(reset.get("observation", ""))
        sys_prompt = (
            "Solve the interactive task step by step. Think briefly and end each turn with 'Action: <action>'."
        )
        if context:
            sys_prompt = f"{sys_prompt}\n\n{context}"
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": obs_text},
        ]
        agent_tokens = 0
        reward = 0.0
        steps = 0
        try:
            for _ in range(self.max_steps):
                steps += 1
                req_body = {
                    "model": self.cfg.agent_model,
                    "messages": messages,
                    "temperature": float(self.cfg.temperature),
                    "top_p": float(self.cfg.top_p),
                    "max_tokens": 512,
                }
                if seed is not None:
                    req_body["seed"] = int(seed)
                chat = _post_json(
                    f"{self.cfg.vllm_url.rstrip('/')}/chat/completions",
                    req_body,
                    api_key=self.cfg.agent_api_key,
                )
                reply = chat["choices"][0]["message"]["content"]
                usage = chat.get("usage") or {}
                agent_tokens += int(usage.get("total_tokens", 0))
                messages.append({"role": "assistant", "content": reply})
                action = _extract_react_action(reply)
                step_resp = _post_json(
                    f"{self.env_url.rstrip('/')}/step", {"id": env_idx, "action": action}
                )
                reward = _normalize_reward(self.dataset, float(step_resp.get("reward", 0.0)))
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
        agent_latency_s = time.perf_counter() - t0
        latency_s = agent_latency_s + ret_ms / 1000.0
        return {
            "task_id": task_id,
            "quality": reward,
            "tokens": float(agent_tokens + ret_tokens),
            "agent_tokens": float(agent_tokens),
            "retrieval_tokens": float(ret_tokens),
            "latency_s": latency_s,
            "agent_latency_s": agent_latency_s,
            "retrieval_ms": ret_ms,
            "steps": steps,
            "context": context,
            "model": self.cfg.agent_model,
            "decoding_key": f"temp={self.cfg.temperature},top_p={self.cfg.top_p}",
        }

    def evaluate_task(
        self,
        plan_config: dict | None,
        task_id: str,
        query_text: str,
        query_emb: np.ndarray,
    ) -> dict:
        prepared = self.prepare_context(plan_config, task_id, query_text, query_emb)
        return self.run_agent(task_id, prepared)
