from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from coat.optimizer import space as PC
from coat.store.pg_store import TrajectoryItem
from coat.store.rerankers import filter_llm_scores, rerank_http, rerank_utility


@dataclass
class RetrievalResult:
    context: str
    selected_ids: list[int]
    retrieval_ms: float
    retrieval_tokens: int


def _format_item(it: TrajectoryItem, view: str) -> str:
    if view == "map:compact":
        return f"[Task {it.task_id} | score={it.final_score:.1f}] {it.summary[:160]}"
    if view == "map:actions":
        acts = "; ".join(str(st.get("action", "")) for st in it.steps[:8])
        return f"[Task {it.task_id}] Actions: {acts or it.summary[:160]}"
    if view == "map:step_window":
        steps = "; ".join(
            f"{st.get('action', '')} -> {st.get('observation', '')}"
            for st in it.steps[:5]
        )
        return f"[Task {it.task_id}] {steps or it.text[:240]}"
    return f"[Task {it.task_id} | score={it.final_score:.1f}] {it.text}"


def execute_plan(
    store,
    plan_config: dict,
    *,
    query_text: str,
    query_emb: np.ndarray,
    env: str = "scienceworld",
    exclude_task_id: int | None = None,
    colbert_url: str = "",
    rerank_url: str = "",
) -> RetrievalResult:
    t0 = time.perf_counter()
    plan = PC.plan_of(plan_config)
    stack: list[list[TrajectoryItem]] = []
    retrieval_tokens = 0
    active_view = "full"

    for grp in plan:
        p = dict(grp.params)
        if grp.op == "Q":
            stack.append([])
        elif grp.op == "VECTOR":
            stack.pop()
            idx_kind = "ivf" if grp.impl == "vector:ivf" else "hnsw"
            res = store.vector_search(
                query_emb,
                env=env,
                col=str(p.get("col", "task")),
                top_n=int(p.get("n", 16)),
                vthr=float(p.get("vthr", 0.0)),
                exclude_task_id=exclude_task_id,
                index_kind=idx_kind,
            )
            stack.append(res)
        elif grp.op == "GRAPH":
            cur = stack.pop()
            mode = grp.impl.split(":")[1] if ":" in grp.impl else "bfs"
            res = store.graph_expand(
                cur,
                depth=int(p.get("depth", 1)),
                fanout=int(p.get("fanout", 4)),
                direction=str(p.get("dir", "forward")),
                mode=mode,
                width=int(p.get("width", 4)),
            )
            stack.append(res)
        elif grp.op == "JOIN":
            if grp.impl == "join:fk":
                cur = stack.pop()
                stack.append(store.join_fk_to_sessions(cur))
            else:
                right = stack.pop()
                left = stack.pop()
                merged: dict[int, TrajectoryItem] = {it.item_id: it for it in left}
                for it in right:
                    if it.item_id in merged:
                        merged[it.item_id].score += it.score
                    else:
                        merged[it.item_id] = it
                if grp.impl == "join:llm":
                    retrieval_tokens += min(int(p.get("cover", 8)), len(merged)) * 64
                stack.append(sorted(merged.values(), key=lambda x: -x.score))
        elif grp.op == "FILTER":
            cur = stack.pop()
            if grp.impl == "filter:outcome":
                want = p.get("outcome") == "success"
                kept = [it for it in cur if it.success == want]
                stack.append(kept or cur[:2])
            elif grp.impl == "filter:max_steps":
                lim = int(p.get("maxsteps", 20))
                kept = [it for it in cur if it.n_steps <= lim]
                stack.append(kept or cur[:2])
            elif grp.impl == "filter:llm":
                kept, tok = filter_llm_scores(
                    query_text,
                    cur,
                    cover=int(p.get("cover", 16)),
                    tau=float(p.get("tau", 0.5)),
                )
                retrieval_tokens += tok
                stack.append(kept)
            else:
                stack.append(cur)
        elif grp.op == "RERANK":
            cur = stack.pop()
            if grp.impl == "rerank:utility":
                stack.append(rerank_utility(cur))
            elif grp.impl == "rerank:colbert":
                stack.append(
                    rerank_http(
                        query_text,
                        cur,
                        url=colbert_url,
                        model="lightonai/GTE-ModernColBERT-v1",
                    )
                )
            elif grp.impl == "rerank:cross":
                stack.append(
                    rerank_http(
                        query_text,
                        cur,
                        url=rerank_url,
                        model="Qwen/Qwen3-Reranker-0.6B",
                    )
                )
            elif grp.impl == "rerank:llm":
                cov = int(p.get("cover", 16))
                retrieval_tokens += min(cov, len(cur)) * 96
                stack.append(rerank_http(query_text, cur[:cov]) + cur[cov:])
            else:
                stack.append(cur)
        elif grp.op == "MAP":
            if grp.impl == "map:subgoals":
                retrieval_tokens += 128
            else:
                active_view = grp.impl
                if grp.impl in ("map:extract", "map:summary", "map:first_div"):
                    retrieval_tokens += min(len(stack[-1]), 8) * 120
        elif grp.op == "INJECT":
            cur = stack.pop() if stack else []
            blocks = []
            sel_ids = []
            if grp.impl == "inject:topk":
                k = int(p.get("k", 5))
                for it in cur[:k]:
                    blocks.append(_format_item(it, active_view))
                    sel_ids.append(it.item_id)
            else:
                budget_chars = int(p.get("budget", 4096)) * 4
                used = 0
                for it in cur:
                    txt = _format_item(it, active_view)
                    if blocks and used + len(txt) > budget_chars:
                        break
                    blocks.append(txt)
                    sel_ids.append(it.item_id)
                    used += len(txt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(
                context="\n\n".join(blocks),
                selected_ids=sel_ids,
                retrieval_ms=round(elapsed_ms, 3),
                retrieval_tokens=retrieval_tokens,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RetrievalResult(
        context="",
        selected_ids=[],
        retrieval_ms=round(elapsed_ms, 3),
        retrieval_tokens=retrieval_tokens,
    )
