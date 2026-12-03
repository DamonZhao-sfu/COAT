from __future__ import annotations

import json
import urllib.request

from coat.store.pg_store import TrajectoryItem


def rerank_utility(items: list[TrajectoryItem]) -> list[TrajectoryItem]:
    return sorted(items, key=lambda it: (-(it.final_score / 100.0), -it.score))


def _lexical_overlap(query: str, text: str) -> float:
    q_toks = set(query.lower().split())
    t_toks = set(text.lower().split())
    if not q_toks or not t_toks:
        return 0.0
    return len(q_toks & t_toks) / max(len(q_toks), 1)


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
        try:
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
        except Exception:
            pass
    for it in items:
        it.score = 0.65 * it.score + 0.35 * _lexical_overlap(query, it.text)
    return sorted(items, key=lambda x: -x.score)


def filter_llm_scores(
    query: str,
    items: list[TrajectoryItem],
    *,
    cover: int = 16,
    tau: float = 0.5,
) -> tuple[list[TrajectoryItem], int]:
    head = items[:cover]
    kept = []
    tokens = 0
    for it in head:
        rel = 0.7 * it.score + 0.3 * _lexical_overlap(query, it.text)
        tokens += max(len(it.text.split()), 16)
        if rel >= tau:
            it.score = rel
            kept.append(it)
    return kept or head[:1], tokens
