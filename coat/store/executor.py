from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass

import numpy as np

from coat.optimizer import space as PC
from coat.store.pg_store import TrajectoryItem
from coat.store.rerankers import (
    embed_text_http,
    filter_llm_scores,
    format_view_text,
    llm_operator_call,
    rerank_http,
    rerank_utility,
)


@dataclass
class RetrievalResult:
    context: str
    selected_ids: list[int]
    retrieval_ms: float
    retrieval_tokens: int


@dataclass
class _BranchState:
    items: list[TrajectoryItem]
    active_view: str = "full"
    active_window: int = 5
    distilled_note: str = ""
    effective_query: str = ""
    effective_emb: np.ndarray | None = None
    prefix_key: tuple = ()


def _estimate_tokens(text: str) -> int:
    """Lightweight token estimator (~1.3 tokens per whitespace word)."""
    if not text:
        return 0
    return max(1, int(round(len(text.split()) * 1.3)))


def _format_item(it: TrajectoryItem, view: str, *, window: int = 5) -> str:
    if view == "map:compact":
        return f"[Task {it.task_id} | score={it.final_score:.1f}] {it.summary[:160]}"
    if view == "map:actions":
        acts = "; ".join(str(st.get("action", "")) for st in it.steps[:8])
        return f"[Task {it.task_id}] Actions: {acts or it.summary[:160]}"
    if view == "map:drop_thought":
        steps = "; ".join(
            f"Act: {st.get('action', '')} | Obs: {st.get('observation', '')}"
            for st in it.steps[:8]
        )
        return f"[Task {it.task_id}] {steps or it.text[:240]}"
    if view == "map:action_obs":
        steps = "; ".join(
            f"{st.get('action', '')} -> {st.get('observation', '')}"
            for st in it.steps[:8]
        )
        return f"[Task {it.task_id}] {steps or it.text[:240]}"
    if view == "map:step_window":
        steps = "; ".join(
            f"{st.get('action', '')} -> {st.get('observation', '')}"
            for st in it.steps[: max(1, int(window))]
        )
        return f"[Task {it.task_id}] {steps or it.text[:240]}"
    if it.steps:
        step_lines = []
        for idx, st in enumerate(it.steps, start=1):
            parts = []
            if st.get("thought"):
                parts.append(f"Thought: {st['thought']}")
            if st.get("action"):
                parts.append(f"Action: {st['action']}")
            if st.get("observation"):
                parts.append(f"Obs: {st['observation']}")
            if parts:
                step_lines.append(f"Step {idx}: " + " | ".join(parts))
        if step_lines:
            return (
                f"[Task {it.task_id} | score={it.final_score:.1f}] {it.text}\n"
                + "\n".join(step_lines)
            )
    return f"[Task {it.task_id} | score={it.final_score:.1f}] {it.text}"


def _parse_ranked_indices(reply: str, n: int) -> list[int]:
    order: list[int] = []
    seen: set[int] = set()
    for m in re.findall(r"\d+", reply):
        idx = int(m)
        if 0 <= idx < n and idx not in seen:
            seen.add(idx)
            order.append(idx)
    return order


def _make_pair(l_it: TrajectoryItem, r_it: TrajectoryItem) -> TrajectoryItem:
    return TrajectoryItem(
        item_id=l_it.item_id * 1_000_003 + r_it.item_id,
        item_type="pair",
        task_id=l_it.task_id,
        score=l_it.score + r_it.score,
        success=l_it.success or r_it.success,
        n_steps=l_it.n_steps + r_it.n_steps,
        final_score=max(l_it.final_score, r_it.final_score),
        text=f"[A] {l_it.text}\n[B] {r_it.text}",
        summary=f"{l_it.summary} || {r_it.summary}",
        steps=l_it.steps + r_it.steps,
        embedding=l_it.embedding,
        session_id=l_it.session_id,
    )


def _semantic_map_prompt(impl: str, effective_query: str, docs: list[str]) -> str:
    joined = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs))
    if impl == "map:extract":
        return (
            f"Extract concise reusable rules and key insights from these trajectories for task: {effective_query}\n"
            f"{joined}\nReturn bullet-point insights."
        )
    if impl == "map:summary":
        return (
            f"Synthesize a concise high-level summary of the successful strategy for task: {effective_query}\n"
            f"{joined}\nReturn a compact strategy summary."
        )
    # map:first_div (contrastive first-divergence analysis)
    return (
        f"Contrast these trajectory pairs and identify the first critical divergence between success and failure for task: {effective_query}\n"
        f"{joined}\nExplain what action to take and what pitfall to avoid."
    )


def execute_plan(
    store,
    plan_config: dict,
    *,
    query_text: str,
    query_emb: np.ndarray,
    env: str = "scienceworld",
    exclude_task_id: int | None = None,
    colbert_url: str = "",
    colbert_model: str = "lightonai/GTE-ModernColBERT-v1",
    rerank_url: str = "",
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B",
    embed_url: str = "",
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
    vllm_url: str = "",
    llm_model: str = "Qwen/Qwen3.8-27B",
    api_key: str = "",
) -> RetrievalResult:
    t0 = time.perf_counter()
    plan = PC.plan_of(plan_config)
    stack: list[_BranchState] = []
    # Query-rooted prefix cache so two-branch fork-join plans share identical prefixes
    prefix_cache: dict[tuple, _BranchState] = {}
    retrieval_tokens = 0

    for grp in plan:
        p = dict(grp.params)
        step_sig = (grp.op, grp.impl, grp.params)

        if grp.op == "Q":
            stack.append(
                _BranchState(
                    items=[],
                    effective_query=query_text,
                    effective_emb=query_emb,
                    prefix_key=(step_sig,),
                )
            )
            continue

        if grp.op == "VECTOR":
            st = stack.pop()
            next_key = st.prefix_key + (step_sig,)
            if next_key in prefix_cache:
                cached = prefix_cache[next_key]
                stack.append(
                    _BranchState(
                        items=[copy.copy(it) for it in cached.items],
                        active_view=cached.active_view,
                        active_window=cached.active_window,
                        distilled_note=cached.distilled_note,
                        effective_query=cached.effective_query,
                        effective_emb=cached.effective_emb,
                        prefix_key=next_key,
                    )
                )
                continue
            idx_kind = "ivf" if grp.impl == "vector:ivf" else "hnsw"
            res = store.vector_search(
                st.effective_emb if st.effective_emb is not None else query_emb,
                env=env,
                col=str(p.get("col", "task")),
                top_n=int(p.get("n", 16)),
                vthr=float(p.get("vthr", 0.0)),
                exclude_task_id=exclude_task_id,
                index_kind=idx_kind,
            )
            st.items = res
            st.prefix_key = next_key
            prefix_cache[next_key] = _BranchState(
                items=list(res),
                active_view=st.active_view,
                active_window=st.active_window,
                distilled_note=st.distilled_note,
                effective_query=st.effective_query,
                effective_emb=st.effective_emb,
                prefix_key=next_key,
            )
            stack.append(st)

        elif grp.op == "GRAPH":
            st = stack.pop()
            next_key = st.prefix_key + (step_sig,)
            if next_key in prefix_cache:
                cached = prefix_cache[next_key]
                stack.append(
                    _BranchState(
                        items=[copy.copy(it) for it in cached.items],
                        active_view=cached.active_view,
                        active_window=cached.active_window,
                        distilled_note=cached.distilled_note,
                        effective_query=cached.effective_query,
                        effective_emb=cached.effective_emb,
                        prefix_key=next_key,
                    )
                )
                continue
            mode = grp.impl.split(":")[1] if ":" in grp.impl else "bfs"
            res = store.graph_expand(
                st.items,
                depth=int(p.get("depth", 1)),
                fanout=int(p.get("fanout", 4)),
                direction=str(p.get("dir", "forward")),
                mode=mode,
                width=int(p.get("width", 4)),
            )
            st.items = res
            st.prefix_key = next_key
            prefix_cache[next_key] = _BranchState(
                items=list(res),
                active_view=st.active_view,
                active_window=st.active_window,
                distilled_note=st.distilled_note,
                effective_query=st.effective_query,
                effective_emb=st.effective_emb,
                prefix_key=next_key,
            )
            stack.append(st)

        elif grp.op == "JOIN":
            if grp.impl == "join:fk":
                st = stack.pop()
                next_key = st.prefix_key + (step_sig,)
                if next_key in prefix_cache:
                    cached = prefix_cache[next_key]
                    stack.append(
                        _BranchState(
                            items=list(cached.items),
                            active_view=cached.active_view,
                            active_window=cached.active_window,
                            distilled_note=cached.distilled_note,
                            effective_query=cached.effective_query,
                            effective_emb=cached.effective_emb,
                            prefix_key=next_key,
                        )
                    )
                    continue
                if st.items and st.items[0].item_type == "session":
                    res = store.join_fk_to_steps(st.items)
                else:
                    res = store.join_fk_to_sessions(st.items)
                st.items = res
                st.prefix_key = next_key
                prefix_cache[next_key] = _BranchState(
                    items=list(res),
                    active_view=st.active_view,
                    active_window=st.active_window,
                    distilled_note=st.distilled_note,
                    effective_query=st.effective_query,
                    effective_emb=st.effective_emb,
                    prefix_key=next_key,
                )
                stack.append(st)
            elif grp.impl == "join:key_pair":
                right_st = stack.pop()
                left_st = stack.pop()
                right_by_task: dict[int, list[TrajectoryItem]] = {}
                for it in right_st.items:
                    right_by_task.setdefault(it.task_id, []).append(it)
                paired: list[TrajectoryItem] = []
                for l_it in left_st.items:
                    for r_it in right_by_task.get(l_it.task_id, ()):
                        if r_it.item_id != l_it.item_id:
                            paired.append(_make_pair(l_it, r_it))
                merged_note = "\n".join(
                    n for n in (left_st.distilled_note, right_st.distilled_note) if n
                )
                stack.append(
                    _BranchState(
                        items=sorted(paired, key=lambda x: -x.score),
                        active_view=left_st.active_view,
                        active_window=left_st.active_window,
                        distilled_note=merged_note,
                        effective_query=left_st.effective_query or query_text,
                        effective_emb=left_st.effective_emb,
                        prefix_key=(left_st.prefix_key, right_st.prefix_key, step_sig),
                    )
                )
            elif grp.impl == "join:llm":
                right_st = stack.pop()
                left_st = stack.pop()
                cov = int(p.get("cover", 8))
                view = str(p.get("view", "full"))
                # Construct candidate cross-branch pairs in interleaved rank order (not only left[0])
                cand_pairs: list[TrajectoryItem] = []
                seen_pair_ids: set[tuple[int, int]] = set()
                l_pool = left_st.items[:cov]
                r_pool = right_st.items[:cov]
                for l_it, r_it in zip(l_pool, r_pool):
                    key = (l_it.item_id, r_it.item_id)
                    if l_it.item_id != r_it.item_id and key not in seen_pair_ids:
                        seen_pair_ids.add(key)
                        cand_pairs.append(_make_pair(l_it, r_it))
                    if len(cand_pairs) >= cov:
                        break
                if len(cand_pairs) < cov:
                    for offset in range(1, max(len(l_pool), len(r_pool))):
                        for li, l_it in enumerate(l_pool):
                            ri = (li + offset) % len(r_pool) if r_pool else -1
                            if ri < 0:
                                continue
                            r_it = r_pool[ri]
                            key = (l_it.item_id, r_it.item_id)
                            if l_it.item_id != r_it.item_id and key not in seen_pair_ids:
                                seen_pair_ids.add(key)
                                cand_pairs.append(_make_pair(l_it, r_it))
                            if len(cand_pairs) >= cov:
                                break
                        if len(cand_pairs) >= cov:
                            break
                if cand_pairs:
                    prompt = (
                        f"Rank candidate trajectory pairs by contrastive usefulness for task: {left_st.effective_query}\n"
                        + "\n".join(
                            f"[{i}] {format_view_text(it, view)}"
                            for i, it in enumerate(cand_pairs)
                        )
                        + "\nReturn ranked indices as comma-separated integers."
                    )
                    reply, tok = llm_operator_call(
                        prompt,
                        vllm_url=vllm_url,
                        model=llm_model,
                        api_key=api_key,
                        max_tokens=128,
                    )
                    retrieval_tokens += tok
                    rank_idx = _parse_ranked_indices(reply, len(cand_pairs))
                    if rank_idx:
                        rest = [i for i in range(len(cand_pairs)) if i not in set(rank_idx)]
                        cand_pairs = [cand_pairs[i] for i in rank_idx + rest]
                merged_note = "\n".join(
                    n for n in (left_st.distilled_note, right_st.distilled_note) if n
                )
                stack.append(
                    _BranchState(
                        items=cand_pairs,
                        active_view=left_st.active_view,
                        active_window=left_st.active_window,
                        distilled_note=merged_note,
                        effective_query=left_st.effective_query or query_text,
                        effective_emb=left_st.effective_emb,
                        prefix_key=(left_st.prefix_key, right_st.prefix_key, step_sig),
                    )
                )
            else:
                right_st = stack.pop()
                left_st = stack.pop()
                merged: dict[int, TrajectoryItem] = {it.item_id: it for it in left_st.items}
                for it in right_st.items:
                    if it.item_id in merged:
                        merged[it.item_id].score += it.score
                    else:
                        merged[it.item_id] = it
                ordered = sorted(merged.values(), key=lambda x: -x.score)
                merged_note = "\n".join(
                    n for n in (left_st.distilled_note, right_st.distilled_note) if n
                )
                stack.append(
                    _BranchState(
                        items=ordered,
                        active_view=left_st.active_view,
                        active_window=left_st.active_window,
                        distilled_note=merged_note,
                        effective_query=left_st.effective_query or query_text,
                        effective_emb=left_st.effective_emb,
                        prefix_key=(left_st.prefix_key, right_st.prefix_key, step_sig),
                    )
                )

        elif grp.op == "FILTER":
            st = stack.pop()
            if grp.impl == "filter:outcome":
                want = p.get("outcome") == "success"
                kept = [it for it in st.items if it.success == want]
                st.items = kept
            elif grp.impl == "filter:max_steps":
                lim = int(p.get("maxsteps", 20))
                kept = [it for it in st.items if it.n_steps <= lim]
                st.items = kept
            elif grp.impl == "filter:llm":
                kept, tok = filter_llm_scores(
                    st.effective_query or query_text,
                    st.items,
                    cover=int(p.get("cover", 16)),
                    tau=float(p.get("tau", 0.5)),
                    view=str(p.get("view", "full")),
                    vllm_url=vllm_url,
                    model=llm_model,
                    api_key=api_key,
                )
                retrieval_tokens += tok
                st.items = kept
            st.prefix_key = st.prefix_key + (step_sig,)
            stack.append(st)

        elif grp.op == "RERANK":
            st = stack.pop()
            q_for_rank = st.effective_query or query_text
            if grp.impl == "rerank:utility":
                st.items = rerank_utility(st.items)
            elif grp.impl == "rerank:colbert":
                st.items = rerank_http(
                    q_for_rank,
                    st.items,
                    url=colbert_url,
                    model=colbert_model,
                )
            elif grp.impl == "rerank:cross":
                st.items = rerank_http(
                    q_for_rank,
                    st.items,
                    url=rerank_url,
                    model=rerank_model,
                )
            elif grp.impl == "rerank:llm":
                cov = int(p.get("cover", 16))
                view = str(p.get("view", "full"))
                head = st.items[:cov]
                if head:
                    prompt = (
                        f"Rerank trajectories by usefulness for task: {q_for_rank}\n"
                        + "\n".join(
                            f"[{i}] {format_view_text(it, view)}"
                            for i, it in enumerate(head)
                        )
                        + "\nReturn ranked indices as comma-separated integers."
                    )
                    reply, tok = llm_operator_call(
                        prompt,
                        vllm_url=vllm_url,
                        model=llm_model,
                        api_key=api_key,
                        max_tokens=128,
                    )
                    retrieval_tokens += tok
                    rank_idx = _parse_ranked_indices(reply, len(head))
                    if rank_idx:
                        rest = [i for i in range(len(head)) if i not in set(rank_idx)]
                        reranked = [head[i] for i in rank_idx + rest]
                    else:
                        reranked = rerank_http(q_for_rank, head)
                    st.items = reranked + st.items[cov:]
            st.prefix_key = st.prefix_key + (step_sig,)
            stack.append(st)

        elif grp.op == "MAP":
            st = stack[-1]
            if grp.impl == "map:subgoals":
                prompt = f"Decompose the task into concise subgoals:\n{st.effective_query or query_text}"
                reply, tok = llm_operator_call(
                    prompt,
                    vllm_url=vllm_url,
                    model=llm_model,
                    api_key=api_key,
                    max_tokens=128,
                )
                retrieval_tokens += tok
                subgoals_text = reply.strip()
                if subgoals_text:
                    st.effective_query = f"{query_text}\nSubgoals: {subgoals_text}"
                else:
                    st.effective_query = f"{query_text}\nSubgoals"
                # Re-embed decomposed query so downstream VECTOR retrieval uses subgoals
                st.effective_emb = embed_text_http(
                    st.effective_query,
                    embed_url=embed_url,
                    model=embed_model,
                    fallback_emb=st.effective_emb if st.effective_emb is not None else query_emb,
                )
            else:
                st.active_view = grp.impl
                if grp.impl == "map:step_window":
                    st.active_window = int(p.get("window", 5))
                if grp.impl in ("map:extract", "map:summary", "map:first_div"):
                    cov = int(p.get("cover", 8))
                    view = str(p.get("view", "full"))
                    head = st.items[:cov]
                    if head:
                        docs = [format_view_text(it, view) for it in head]
                        prompt = _semantic_map_prompt(
                            grp.impl, st.effective_query or query_text, docs
                        )
                        reply, tok = llm_operator_call(
                            prompt,
                            vllm_url=vllm_url,
                            model=llm_model,
                            api_key=api_key,
                            max_tokens=256,
                        )
                        retrieval_tokens += tok
                        if reply.strip():
                            st.distilled_note = reply.strip()
            st.prefix_key = st.prefix_key + (step_sig,)

        elif grp.op == "INJECT":
            st = stack.pop() if stack else _BranchState(items=[])
            blocks: list[str] = []
            sel_ids: list[int] = []
            if st.distilled_note:
                blocks.append(f"[Distilled Experience]\n{st.distilled_note}")
            # When a semantic MAP distills trajectories into a concise note, inject compact
            # supporting summaries rather than verbose raw steps so semantic MAP genuinely
            # compresses noisy trajectories while still respecting k and token budget.
            item_view = (
                "map:compact"
                if (
                    st.distilled_note
                    and st.active_view in ("map:extract", "map:summary", "map:first_div")
                )
                else st.active_view
            )
            if grp.impl == "inject:topk":
                k = int(p.get("k", 5))
                for it in st.items[:k]:
                    blocks.append(
                        _format_item(it, item_view, window=st.active_window)
                    )
                    sel_ids.append(it.item_id)
            else:
                budget_tokens = int(p.get("budget", 4096))
                used = sum(_estimate_tokens(b) for b in blocks)
                for it in st.items:
                    txt = _format_item(it, item_view, window=st.active_window)
                    tok_cost = _estimate_tokens(txt)
                    if blocks and used + tok_cost > budget_tokens:
                        break
                    blocks.append(txt)
                    used += tok_cost
                    sel_ids.append(it.item_id)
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
