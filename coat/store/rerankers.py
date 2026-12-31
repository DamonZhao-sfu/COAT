from __future__ import annotations

import hashlib
import json
import urllib.request

import numpy as np

from coat.store.pg_store import TrajectoryItem


def rerank_utility(items: list[TrajectoryItem]) -> list[TrajectoryItem]:
    return sorted(items, key=lambda it: (-(it.final_score / 100.0), -it.score))


def _lexical_overlap(query: str, text: str) -> float:
    q_toks = set(query.lower().split())
    t_toks = set(text.lower().split())
    if not q_toks or not t_toks:
        return 0.0
    return len(q_toks & t_toks) / max(len(q_toks), 1)


def format_view_text(it: TrajectoryItem, view: str = "full") -> str:
    """Format a trajectory item according to Table 1 LLM view parameter
    {task, summary, actions, action_obs, full}.
    """
    v = str(view).lower()
    if v == "task":
        return f"Task {it.task_id}: {it.summary[:160] or it.text[:160]}"
    if v == "summary":
        return it.summary or it.text[:240]
    if v == "actions":
        acts = "; ".join(str(st.get("action", "")) for st in it.steps[:12])
        return acts or it.summary or it.text[:240]
    if v in ("action_obs", "action+observation"):
        pairs = "; ".join(
            f"{st.get('action', '')} -> {st.get('observation', '')}"
            for st in it.steps[:12]
        )
        return pairs or it.text[:320]
    if it.steps:
        step_lines = "\n".join(
            f"Step {idx}: Action: {st.get('action', '')} | Obs: {str(st.get('observation', ''))[:180]}"
            for idx, st in enumerate(it.steps[:30], 1)
        )
        header = it.summary or it.text[:240]
        return f"{header}\n{step_lines}" if header else step_lines
    return it.text


def embed_text_http(
    text: str,
    *,
    embed_url: str = "",
    model: str = "Qwen/Qwen3-Embedding-0.6B",
    fallback_emb: np.ndarray | None = None,
    timeout: float = 30.0,
) -> np.ndarray:
    """Embed text using OpenAI-compatible embedding server when embed_url is set.
    In smoke mode (embed_url == ''), blends fallback_emb with a deterministic text hash.
    """
    if embed_url:
        payload = json.dumps({"model": model, "input": [text]}).encode("utf-8")
        req = urllib.request.Request(
            embed_url.rstrip("/") + "/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return np.asarray(data["data"][0]["embedding"], dtype=float)
    dim = len(fallback_emb) if fallback_emb is not None else 16
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    delta = rng.standard_normal(dim)
    delta = delta / max(float(np.linalg.norm(delta)), 1e-8)
    if fallback_emb is None:
        return delta
    base = np.asarray(fallback_emb, dtype=float)
    base_n = base / max(float(np.linalg.norm(base)), 1e-8)
    merged = 0.7 * base_n + 0.3 * delta
    return merged / max(float(np.linalg.norm(merged)), 1e-8)


def rerank_http(
    query: str,
    items: list[TrajectoryItem],
    *,
    url: str = "",
    model: str = "",
    timeout: float = 30.0,
) -> list[TrajectoryItem]:
    if not items:
        return []
    if url:
        payload = json.dumps(
            {"model": model, "query": query, "documents": [it.text for it in items]}
        ).encode("utf-8")
        req = urllib.request.Request(
            url.rstrip("/") + "/rerank",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        score_map = {
            int(r["index"]): float(r["relevance_score"])
            for r in data.get("results", [])
        }
        scored = []
        for idx, it in enumerate(items):
            it.score = score_map.get(idx, it.score)
            scored.append(it)
        return sorted(scored, key=lambda x: -x.score)
    for it in items:
        it.score = 0.65 * it.score + 0.35 * _lexical_overlap(query, it.text)
    return sorted(items, key=lambda x: -x.score)


def llm_operator_call(
    prompt: str,
    *,
    vllm_url: str = "",
    model: str = "Qwen/Qwen3.8-27B",
    api_key: str = "",
    max_tokens: int = 256,
    timeout: float = 60.0,
) -> tuple[str, int]:
    """Invoke the OpenAI-compatible LLM server for retrieval-time LLM operators.

    Returns ``(response_text, total_tokens)`` using exact ``usage.total_tokens``
    when ``vllm_url`` is configured; falls back to offline word-count accounting only
    in CPU smoke mode (``vllm_url == ""``).
    """
    if vllm_url:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            vllm_url.rstrip("/") + "/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        tok = int(
            usage.get(
                "total_tokens",
                int(usage.get("prompt_tokens", 0))
                + int(usage.get("completion_tokens", 0)),
            )
        )
        return text, tok
    prompt_est = max(int(round(len(prompt.split()) * 1.3)), 16)
    return "", prompt_est


def filter_llm_scores(
    query: str,
    items: list[TrajectoryItem],
    *,
    cover: int = 16,
    tau: float = 0.5,
    view: str = "full",
    vllm_url: str = "",
    model: str = "Qwen/Qwen3.8-27B",
    api_key: str = "",
) -> tuple[list[TrajectoryItem], int]:
    head = items[:cover]
    kept = []
    tokens = 0
    for it in head:
        doc_text = format_view_text(it, view)
        if vllm_url:
            prompt = (
                f"Rate relevance in [0,1] of the trajectory to the task.\n"
                f"Task: {query}\nTrajectory: {doc_text}\nReply with a single number."
            )
            reply, tok = llm_operator_call(
                prompt, vllm_url=vllm_url, model=model, api_key=api_key, max_tokens=16
            )
            tokens += tok
            try:
                rel = float(reply.strip().split()[0])
            except Exception:
                rel = 0.7 * it.score + 0.3 * _lexical_overlap(query, doc_text)
        else:
            rel = 0.7 * it.score + 0.3 * _lexical_overlap(query, doc_text)
            tokens += max(int(round((len(query.split()) + len(doc_text.split())) * 1.3)), 16)
        if rel >= tau:
            it.score = rel
            kept.append(it)
    return kept or head[:1], tokens
