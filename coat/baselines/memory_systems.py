from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from coat.config import load_json_config
from coat.store.pg_store import TrajectoryItem
from coat.store.rerankers import format_view_text, llm_operator_call


# ------------------------------------------------------------------ Shared rendering & prompt templates

EXPEL_RULE_TEMPLATES: dict[str, str] = {
    "alfworld": (
        "The following are some experiences you gathered on similar household tasks. "
        "Use these as references to help you perform this task:\n{rules}\n\n"
    ),
    "webshop": (
        "The following are some experiences (in decreasing order of importance) you gathered on "
        "tasks of purchasing items requested by a user by interacting with an online website. "
        "Use these experiences as useful references to help you perform better on this task:\n{rules}\n\n"
    ),
    "scienceworld": (
        "The following are some experiences you gathered on similar scientific reasoning tasks "
        "in ScienceWorld. Use these as references to help you perform this task:\n{rules}\n\n"
    ),
}

EXPEL_FORMAT_RULES_OP = (
    "<OPERATION> <RULE NUMBER>: <RULE>\n\n"
    "The available operations are: AGREE, REMOVE, EDIT, ADD. "
    "Do at most 4 operations and each existing rule can only get at most 1 operation."
)

EXPEL_COMPARE_PROMPT = (
    "You are an advanced reasoning agent that extracts general, high-level insights "
    "by comparing successful and failed task trajectories in the {env} environment.\n\n"
    "TRIAL TASK:\n{task}\n\nSUCCESSFUL TRIAL:\n{success_history}\n\n"
    "FAILED TRIAL:\n{fail_history}\n\nEXISTING RULES:\n{existing_rules}\n\n"
    "Perform operations (ADD, EDIT, REMOVE, or AGREE) to capture general, actionable tips.\n"
    "{format_rules}"
)

EXPEL_ALL_SUCCESS_PROMPT = (
    "You are an advanced reasoning agent that extracts general, high-level insights "
    "from successful task trajectories in the {env} environment.\n\n"
    "SUCCESSFUL TRIALS:\n{success_history}\n\nEXISTING RULES:\n{existing_rules}\n\n"
    "Perform operations (ADD, EDIT, REMOVE, or AGREE) to capture general strategies.\n"
    "{format_rules}"
)

EXPEL_OP_RE = re.compile(r"^(AGREE|REMOVE|EDIT|ADD)\s+(\d+)\s*:\s*(.+)$", re.IGNORECASE)

GM_SUCCESS_HEADER = (
    "## Your Own Past Successes (Execution Patterns)\n"
    "Here are examples of successful execution processes you've previously used on similar tasks.\n"
    "Pay special attention to the step-by-step procedures and strategies, especially when encountering "
    "obstacles:\n\n"
)
GM_INSIGHT_HEADER = (
    "## Key Insights from Related Tasks\n"
    "The following are insights gathered during the execution of similar tasks. You may refer to them during "
    "your task execution to improve problem-solving accuracy.\n\n"
)
GM_RERANK_SYSTEM = (
    "You are a memory relevance evaluator. Given a new query task and a past successful task trajectory, "
    "rate how useful and transferable the past trajectory is for solving the new task on an integer scale "
    "from 1 (not useful) to 10 (highly useful). Respond with ONLY a single integer between 1 and 10."
)
GM_RERANK_USER = (
    "Query Task:\n{query_scenario}\n\n"
    "Past Trajectory:\n{trajectory}\n\n"
    "Importance score (1-10):"
)

AMEM_STOPWORDS = frozenset(
    {
        "the", "a", "an", "to", "in", "on", "of", "for", "and", "or", "with", "at", "by",
        "from", "is", "are", "be", "that", "this", "it", "you", "your", "me", "find",
        "put", "some", "task", "then", "first", "into", "onto", "under", "near", "also",
        "than", "lower", "higher", "price", "dollars", "color", "size",
    }
)
WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")
FIRST_INT_RE = re.compile(r"\d+")


def _load_baseline_cfg(name: str, env: str) -> dict:
    try:
        raw = load_json_config("memory_baselines.json")
    except Exception:
        return {}
    for entry in raw.get("baselines", []):
        if entry.get("name") == name:
            merged = dict(entry)
            per_ds = (entry.get("per_benchmark") or {}).get(env, {})
            merged.update(per_ds)
            return merged
    return {}


def _render_full_trajectory(s: TrajectoryItem, *, max_steps: int = 30, obs_chars: int = 200) -> str:
    """Render full trajectory card (goal + step-by-step action/observation sequence)."""
    header = s.summary or s.text[:240]
    outcome = "SUCCESS" if s.success else "FAILURE"
    lines = [f"Task: {header} | Outcome: {outcome} ({len(s.steps) or s.n_steps} steps)"]
    for idx, st in enumerate(s.steps[:max_steps], 1):
        act = str(st.get("action", "")).strip()
        obs = " ".join(str(st.get("observation", "")).split())[:obs_chars]
        if obs:
            lines.append(f"Step {idx}: Action: {act} | Obs: {obs}")
        elif act:
            lines.append(f"Step {idx}: Action: {act}")
    if len(s.steps) > max_steps:
        lines.append(f"... (+{len(s.steps) - max_steps} more steps)")
    return "\n".join(lines)


def _render_action_sequence(s: TrajectoryItem, *, max_steps: int = 30) -> str:
    acts = [str(st.get("action", "")).strip() for st in s.steps[:max_steps] if st.get("action")]
    return "\n".join(f"{i}. {a}" for i, a in enumerate(acts, 1))


def _model_and_decoding(runtime_cfg) -> tuple[str, str]:
    if runtime_cfg is None:
        return "Qwen/Qwen3.8-27B", "temp=0.0,top_p=1.0"
    return (
        str(runtime_cfg.agent_model),
        f"temp={runtime_cfg.temperature},top_p={runtime_cfg.top_p}",
    )


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1.0, norms)


def _hash_vec(text: str, dim: int = 16) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in WORD_RE.findall((text or "").lower()):
        vec[hash(tok) % dim] += 1.0
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec


def _session_embedding(s: TrajectoryItem, dim: int = 16) -> np.ndarray:
    if s.embedding is not None and len(s.embedding) > 0:
        v = np.asarray(s.embedding, dtype=np.float32).ravel()
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v
    return _hash_vec(s.summary or s.text, dim=dim)


# ------------------------------------------------------------------ Base class


class BaseMemorySystem:
    """Common interface for experience-memory baselines (Paper Table 3 & Section 7.1-7.2)."""

    name: str = "Base"
    dynamic_policy: bool = False

    def fit(
        self,
        store,
        env: str,
        *,
        dev_ids: Sequence[str] = (),
        task_texts: dict[str, str] | None = None,
        task_embs: dict[str, np.ndarray] | None = None,
        run_agent_fn=None,
        runtime_cfg=None,
        mode: str = "smoke",
        cache_dir: Path | None = None,
    ) -> None:
        return None

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        raise NotImplementedError


# ------------------------------------------------------------------ 0. NoMemory


class NoMemoryBaseline(BaseMemorySystem):
    """Agent without trajectory retrieval (NoMemory)."""

    name = "NoMemory"

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "",
            "retrieval_tokens": 0.0,
            "retrieval_ms": 0.0,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": None,
        }


# ------------------------------------------------------------------ 1. Mem^p (zjunlp/MemP @ 3066a1b)


class MemPBaseline(BaseMemorySystem):
    """Mem^p (Fang et al., 2025; upstream ``zjunlp/MemP`` @ 3066a1b).

    Builds procedural memory scripts over all TRAIN trajectories (filtered to successful
    episodes) and performs flat dense vector retrieval (default top_k=10, L2 distance <= 0.5).
    """

    name = "MemP"

    def __init__(self, top_k: int | None = None, search_n: int = 32, dist_thr: float = 0.5) -> None:
        self.top_k_override = top_k
        self.search_n = int(search_n)
        self.dist_thr = float(dist_thr)
        self.procedures: dict[int, str] = {}

    def fit(self, store, env: str, **kwargs) -> None:
        self.procedures.clear()
        for s in store.list_train_sessions(env, limit=None):
            if not s.success:
                continue
            proc_steps = _render_action_sequence(s, max_steps=30)
            full_card = _render_full_trajectory(s, max_steps=30)
            header = s.summary or s.text[:240]
            if proc_steps:
                self.procedures[s.item_id] = (
                    f"Procedural Script ({header}):\n{proc_steps}\n\nReference Trace:\n{full_card}"
                )
            else:
                self.procedures[s.item_id] = full_card

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        t0 = time.perf_counter()
        cfg = _load_baseline_cfg(self.name, env)
        top_k = int(self.top_k_override if self.top_k_override is not None else cfg.get("default_k", 10))
        seeds = store.vector_search(
            query_emb,
            env=env,
            col="task",
            top_n=max(self.search_n, top_k * 2),
            vthr=0.0,
            exclude_task_id=exclude_task_id,
            index_kind="hnsw",
        )
        sessions = [s for s in store.join_fk_to_sessions(seeds) if s.success]
        # Equivalent L2^2 <= dist_thr on unit vectors corresponds to cos >= 1 - dist_thr / 2.
        min_cos = 1.0 - 0.5 * self.dist_thr
        filtered = [s for s in sessions if s.score >= min_cos]
        chosen = (filtered if len(filtered) >= min(top_k, 3) else sessions)[:top_k]
        blocks = [
            f"[Procedural Memory {idx}]\n{self.procedures.get(s.item_id) or _render_full_trajectory(s)}"
            for idx, s in enumerate(chosen, 1)
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "\n\n".join(blocks),
            "retrieval_tokens": 0.0,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "k": top_k,
                "has_graph": False,
                "has_rerank": False,
                "has_neural_rerank": False,
                "has_filter": False,
                "has_insights": False,
                "has_compact": False,
                "n_llm": 0,
            },
        }


# ------------------------------------------------------------------ 2. ExpeL (LeapLabTHU/ExpeL @ e41ec9a)


def _apply_expel_rule_ops(
    rules: list[dict], response: str, max_rules: int = 15
) -> list[dict]:
    """Apply ExpeL AGREE / REMOVE / EDIT / ADD rule-evolution operations."""
    updated = [dict(r) for r in rules]
    touched: set[int] = set()
    to_remove: set[int] = set()
    ops_applied = 0
    for raw_line in (response or "").splitlines():
        line = raw_line.strip().lstrip("-*• ").strip()
        m = EXPEL_OP_RE.match(line)
        if not m:
            continue
        op = m.group(1).upper()
        idx = int(m.group(2)) - 1
        text = m.group(3).strip()
        if not text:
            continue
        if op == "AGREE":
            if 0 <= idx < len(updated) and idx not in touched:
                updated[idx]["count"] += 1
                touched.add(idx)
                ops_applied += 1
        elif op == "REMOVE":
            if 0 <= idx < len(updated) and idx not in touched:
                to_remove.add(idx)
                touched.add(idx)
                ops_applied += 1
        elif op == "EDIT":
            if 0 <= idx < len(updated) and idx not in touched:
                updated[idx]["rule"] = text
                updated[idx]["count"] = max(updated[idx]["count"], 1)
                touched.add(idx)
                ops_applied += 1
        elif op == "ADD":
            if len(updated) - len(to_remove) < max_rules:
                updated.append({"rule": text, "count": 1})
                ops_applied += 1
        if ops_applied >= 4:
            break
    return [r for i, r in enumerate(updated) if i not in to_remove][:max_rules]


class ExpeLBaseline(BaseMemorySystem):
    """ExpeL (Zhao et al., AAAI 2024; upstream ``LeapLabTHU/ExpeL`` @ e41ec9a).

    Two-phase architecture:
      1. Offline insight extraction via stratified AGREE/EDIT/REMOVE/ADD rule evolution
         over TRAIN trajectories (0 serving-time LLM calls).
      2. Online Experience Recall: dense vector retrieval restricted strictly to
         ``success == True`` trajectories deduplicated by ``task_id``, prepended with
         ExpeL's environment-specific rule template + full trajectory cards.
    """

    name = "ExpeL"

    def __init__(
        self,
        top_k: int | None = None,
        search_n: int = 32,
        max_rules: int = 15,
        n_batches: int = 32,
    ) -> None:
        self.top_k_override = top_k
        self.search_n = int(search_n)
        self.max_rules = int(max_rules)
        self.n_batches = int(n_batches)
        self.insights: list[str] = []

    def fit(
        self,
        store,
        env: str,
        *,
        runtime_cfg=None,
        mode: str = "smoke",
        cache_dir: Path | None = None,
        **kwargs,
    ) -> None:
        cache_path = (
            (cache_dir / f"expel_insights_{env}.json") if cache_dir is not None else None
        )
        if cache_path is not None and cache_path.is_file():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            self.insights = [str(x) for x in data.get("insights", [])][: self.max_rules]
            if self.insights:
                return

        sessions = store.list_train_sessions(env, limit=None)
        succ = [s for s in sessions if s.success]
        fail = [s for s in sessions if not s.success]
        rules: list[dict] = []

        if mode == "full" and runtime_cfg is not None and runtime_cfg.vllm_url and succ:
            by_task: dict[int, list[TrajectoryItem]] = defaultdict(list)
            for s in sessions:
                by_task[s.task_id].append(s)
            pairs = [
                (
                    next(x for x in grp if x.success),
                    next(x for x in grp if not x.success),
                )
                for grp in by_task.values()
                if any(x.success for x in grp) and any(not x.success for x in grp)
            ]
            # Stratified rounds over paired (success, failure) trials, falling back to
            # ExpeL's all-success prompt when no failures exist.
            n_rounds = min(self.n_batches, max(len(pairs), min(len(succ) // 2, self.n_batches)))
            for r_idx in range(max(1, n_rounds)):
                existing_txt = (
                    "\n".join(f"{i}. {r['rule']}" for i, r in enumerate(rules, 1))
                    if rules
                    else "(none)"
                )
                if r_idx < len(pairs):
                    s_ok, s_bad = pairs[r_idx]
                    prompt = EXPEL_COMPARE_PROMPT.format(
                        env=env,
                        task=s_ok.summary or s_ok.text[:240],
                        success_history=_render_full_trajectory(s_ok, max_steps=20)[:1800],
                        fail_history=_render_full_trajectory(s_bad, max_steps=20)[:1800],
                        existing_rules=existing_txt,
                        format_rules=EXPEL_FORMAT_RULES_OP,
                    )
                else:
                    stride = max(1, len(succ) // max(1, n_rounds))
                    batch = succ[(r_idx * stride) % len(succ) : (r_idx * stride) % len(succ) + 3]
                    succ_hist = "\n\n".join(
                        _render_full_trajectory(s, max_steps=20)[:900] for s in batch
                    )
                    prompt = EXPEL_ALL_SUCCESS_PROMPT.format(
                        env=env,
                        success_history=succ_hist,
                        existing_rules=existing_txt,
                        format_rules=EXPEL_FORMAT_RULES_OP,
                    )
                resp, _ = llm_operator_call(
                    prompt,
                    vllm_url=runtime_cfg.vllm_url,
                    model=runtime_cfg.agent_model,
                    api_key=runtime_cfg.agent_api_key,
                    max_tokens=320,
                )
                rules = _apply_expel_rule_ops(rules, resp, max_rules=self.max_rules)

        extracted = [r["rule"] for r in sorted(rules, key=lambda x: -x["count"])]
        if not extracted:
            avg_succ_steps = float(np.mean([s.n_steps for s in succ])) if succ else 8.0
            extracted = [
                f"Follow verified {env} action sequences from successful demonstrations (avg {avg_succ_steps:.1f} steps).",
                "Check object/state preconditions before committing irreversible environment actions.",
                "Detect repeated observations or failed actions early and backtrack rather than looping.",
            ]
            seen_summaries: set[str] = set()
            for s in succ:
                sm = (s.summary or "").strip()
                if sm and sm not in seen_summaries:
                    seen_summaries.add(sm)
                    extracted.append(f"Reuse successful strategy: {sm[:140]}")
                if len(extracted) >= min(self.max_rules, 12):
                    break

        self.insights = extracted[: self.max_rules]
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"env": env, "insights": self.insights}, indent=2),
                encoding="utf-8",
            )

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        t0 = time.perf_counter()
        cfg = _load_baseline_cfg(self.name, env)
        top_k = int(self.top_k_override if self.top_k_override is not None else cfg.get("default_k", 5))
        seeds = store.vector_search(
            query_emb,
            env=env,
            col="task",
            top_n=max(self.search_n, top_k * 3),
            vthr=0.0,
            exclude_task_id=exclude_task_id,
            index_kind="hnsw",
        )
        sessions = store.join_fk_to_sessions(seeds)
        # Strictly outcome_policy == "success_only", deduplicated by task_id first.
        selected: list[TrajectoryItem] = []
        seen_tasks: set[int] = set()
        for s in sessions:
            if not s.success or s.task_id in seen_tasks:
                continue
            seen_tasks.add(s.task_id)
            selected.append(s)
            if len(selected) >= top_k:
                break
        if len(selected) < top_k:
            seen_sids = {s.item_id for s in selected}
            for s in sessions:
                if s.success and s.item_id not in seen_sids:
                    seen_sids.add(s.item_id)
                    selected.append(s)
                    if len(selected) >= top_k:
                        break

        parts: list[str] = []
        if self.insights:
            rules_str = "\n".join(f"{i}. {r}" for i, r in enumerate(self.insights, 1))
            tmpl = EXPEL_RULE_TEMPLATES.get(env, EXPEL_RULE_TEMPLATES["scienceworld"])
            parts.append(tmpl.format(rules=rules_str).strip())
        for idx, s in enumerate(selected, 1):
            parts.append(f"[Successful Trajectory {idx}]\n{_render_full_trajectory(s, max_steps=30)}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "\n\n".join(parts),
            "retrieval_tokens": 0.0,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "k": top_k,
                "n_retrieved_success": len(selected),
                "all_retrieved_success": all(s.success for s in selected),
                "n_insights": len(self.insights),
                "has_graph": False,
                "has_rerank": False,
                "has_neural_rerank": False,
                "has_filter": True,
                "has_insights": bool(self.insights),
                "has_compact": False,
                "n_llm": 0,
            },
        }


# ------------------------------------------------------------------ 3. A-MEM (WujiangXu/A-mem @ f9a173d)


@dataclass(frozen=True)
class _ZettelkastenNote:
    item_id: int
    context: str
    keywords: tuple[str, ...]
    tags: tuple[str, ...]
    content: str


def _extract_amem_keywords(description: str, steps: list[dict], max_kw: int = 8) -> tuple[str, ...]:
    counts: Counter[str] = Counter()
    for w in WORD_RE.findall((description or "").lower()):
        if w not in AMEM_STOPWORDS:
            counts[w] += 2
    for st in steps[:20]:
        act = str(st.get("action") or "").lower()
        head = act.split("[", 1)[0].split("(", 1)[0].strip()
        for w in WORD_RE.findall(head):
            if w not in AMEM_STOPWORDS:
                counts[w] += 1
    return tuple(w for w, _ in counts.most_common(max_kw))


class AMEMBaseline(BaseMemorySystem):
    """A-MEM (Xu et al., NeurIPS 2025; upstream ``WujiangXu/A-mem`` @ f9a173d).

    Zettelkasten memory notes (content, context, keywords, tags) connected by a static
    cosine top-5 (threshold >= 0.6) symmetrized link graph. Online retrieval recalls
    top-k0 seed notes, expands 1-hop Zettelkasten links, applies success/failure capped
    selection (at most top_k // 2 failed notes), and injects note metadata plus full
    trajectory cards (zero serving-time LLM calls).
    """

    name = "A-MEM"

    def __init__(
        self,
        k0: int | None = None,
        top_k: int | None = None,
        link_k: int = 5,
        link_thr: float = 0.6,
    ) -> None:
        self.k0_override = k0
        self.top_k_override = top_k
        self.link_k = int(link_k)
        self.link_thr = float(link_thr)
        self.notes: dict[int, _ZettelkastenNote] = {}
        self.links: dict[int, list[int]] = {}
        self.sessions_by_id: dict[int, TrajectoryItem] = {}

    def fit(self, store, env: str, **kwargs) -> None:
        self.notes.clear()
        self.links.clear()
        self.sessions_by_id.clear()
        sessions = store.list_train_sessions(env, limit=None)
        for s in sessions:
            self.sessions_by_id[s.item_id] = s
            n_steps = int(s.n_steps or len(s.steps))
            bucket = "short" if n_steps <= 8 else ("medium" if n_steps <= 20 else "long")
            outcome = "SUCCESS" if s.success else "FAILURE"
            acts = [str(st.get("action") or "") for st in s.steps[:15] if st.get("action")]
            compact_steps = "; ".join(acts)
            if len(s.steps) > 15:
                compact_steps += f"; ... (+{len(s.steps) - 15} steps)"
            content = (
                f"Goal: {s.summary or s.text[:240]}\n"
                f"Outcome: {outcome} ({n_steps} steps)\n"
                f"Steps: {compact_steps}"
            )
            kws = _extract_amem_keywords(s.summary or s.text, s.steps)
            tags = (env, "success" if s.success else "failure", f"steps:{bucket}")
            self.notes[s.item_id] = _ZettelkastenNote(
                item_id=s.item_id,
                context=f"{env} | {bucket}",
                keywords=kws,
                tags=tags,
                content=content,
            )
        # Build symmetrized cosine top-5 (cos >= 0.6) Zettelkasten link graph when embeddings exist.
        with_emb = [s for s in sessions if s.embedding is not None]
        if len(with_emb) >= 2:
            mat = _l2_normalize_rows(
                np.vstack([np.asarray(s.embedding, dtype=np.float32).ravel() for s in with_emb])
            )
            ids = [s.item_id for s in with_emb]
            adj: dict[int, set[int]] = defaultdict(set)
            n = len(ids)
            block = 512
            for i0 in range(0, n, block):
                i1 = min(n, i0 + block)
                sims = mat[i0:i1] @ mat.T
                for r, i in enumerate(range(i0, i1)):
                    row = sims[r]
                    row[i] = -2.0
                    top = np.argsort(-row)[: self.link_k]
                    for j in top:
                        if float(row[j]) >= self.link_thr:
                            adj[ids[i]].add(ids[int(j)])
                            adj[ids[int(j)]].add(ids[i])
            self.links = {k: sorted(v) for k, v in adj.items()}

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        t0 = time.perf_counter()
        cfg = _load_baseline_cfg(self.name, env)
        k0 = int(self.k0_override if self.k0_override is not None else cfg.get("k0", 4))
        top_k = int(self.top_k_override if self.top_k_override is not None else cfg.get("default_k", 8))

        raw_seeds = store.vector_search(
            query_emb,
            env=env,
            col="task",
            top_n=max(k0 * 4, top_k * 2),
            vthr=0.0,
            exclude_task_id=exclude_task_id,
            index_kind="hnsw",
        )
        all_sessions = store.join_fk_to_sessions(raw_seeds)
        seeds = all_sessions[:k0]
        seed_sids = {s.item_id for s in seeds}

        # 1-hop Zettelkasten link expansion (falling back to store.graph_expand if static links empty).
        cands: dict[int, tuple[TrajectoryItem, float]] = {}
        for s in seeds:
            cands[s.item_id] = (s, s.score + 0.02)
            for nbr_id in self.links.get(s.item_id, ()):
                if nbr_id not in cands and nbr_id in self.sessions_by_id:
                    nbr = self.sessions_by_id[nbr_id]
                    if exclude_task_id is None or nbr.task_id != exclude_task_id:
                        cands[nbr_id] = (nbr, s.score * 0.9)
        if len(cands) <= len(seeds):
            expanded = store.graph_expand(seeds, depth=1, fanout=self.link_k, direction="both", mode="bfs")
            for s in expanded:
                if s.item_id not in cands:
                    cands[s.item_id] = (s, s.score)
        for s in all_sessions:
            if len(cands) >= top_k * 2:
                break
            if s.item_id not in cands:
                cands[s.item_id] = (s, s.score)

        ranked = [it for it, _ in sorted(cands.values(), key=lambda x: -x[1])]
        # success_failure_capped selection: cap failed notes at top_k // 2.
        max_fail = top_k // 2
        selected: list[TrajectoryItem] = []
        n_fail = 0
        for s in ranked:
            if not s.success:
                if n_fail >= max_fail:
                    continue
                n_fail += 1
            selected.append(s)
            if len(selected) >= top_k:
                break

        note_lines = ["## Retrieved Memory Notes (A-MEM Zettelkasten Network)"]
        traj_blocks = []
        for rank, s in enumerate(selected, 1):
            src_tag = "seed" if s.item_id in seed_sids else "1-hop-link"
            note = self.notes.get(s.item_id)
            if note is not None:
                note_lines.append(
                    f"Note {rank} [{src_tag} | {note.context} | "
                    f"tags={', '.join(note.tags)} | keywords={', '.join(note.keywords[:6])}]"
                )
            else:
                note_lines.append(f"Note {rank} [{src_tag} | {env}]")
            traj_blocks.append(f"[A-MEM Trajectory {rank}]\n{_render_full_trajectory(s, max_steps=30)}")

        context = "\n".join(note_lines) + "\n\n" + "\n\n".join(traj_blocks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": context,
            "retrieval_tokens": 0.0,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "k": top_k,
                "has_graph": True,
                "has_rerank": False,
                "has_neural_rerank": False,
                "has_filter": False,
                "has_insights": False,
                "has_compact": False,
                "n_llm": 0,
            },
        }


# ------------------------------------------------------------------ 4. ExpHarness (ulab-uiuc/ExpHarness @ 9dd6b3f)


@dataclass(frozen=True)
class _HarnessPolicy:
    name: str
    search_n: int
    depth: int
    top_k: int
    w_ucb: float


class ExpHarnessBaseline(BaseMemorySystem):
    """ExpHarness / ExpGraph (Feng et al., 2026; upstream ``ulab-uiuc/ExpHarness`` @ 9dd6b3f).

    Builds an experience graph (K_nn=5, cosine >= 0.3, dedup > 0.90) over TRAIN skills/lessons,
    retrieves via Personalized PageRank (restart alpha = 1 / (1 + depth), 10 iterations)
    scored by lambda * normalized_UCB + (1 - lambda) * normalized_cosine, with a DEV-fitted
    single-objective quality policy selector.
    """

    name = "ExpHarness"
    dynamic_policy = True

    POLICY_BANK: tuple[_HarnessPolicy, ...] = (
        _HarnessPolicy("narrow_k3", 8, 1, 3, 0.5),
        _HarnessPolicy("balanced_k5", 16, 1, 5, 0.5),
        _HarnessPolicy("wide_k5_d2", 16, 2, 5, 0.5),
    )

    def __init__(self, ridge_alpha: float = 1.0) -> None:
        self.policies = list(self.POLICY_BANK)
        self.ridge_alpha = float(ridge_alpha)
        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None
        self._default_idx: int = 0
        self._nodes: list[TrajectoryItem] = []
        self._node_emb: np.ndarray = np.zeros((0, 16), dtype=np.float32)
        self._adj: list[list[int]] = []
        self._avg_rewards: np.ndarray = np.zeros(0, dtype=np.float32)

    def _featurize(self, query_text: str, query_emb: np.ndarray | None) -> np.ndarray:
        tok_len = float(len(query_text.split())) / 20.0
        if query_emb is not None and len(query_emb) > 0:
            emb = np.asarray(query_emb, dtype=float).ravel()
            norm = float(np.linalg.norm(emb))
            emb_n = emb / max(norm, 1e-8)
            return np.concatenate([[tok_len], emb_n])
        return np.array([tok_len], dtype=float)

    def _build_experience_graph(self, store, env: str) -> None:
        sessions = store.list_train_sessions(env, limit=None)
        if not sessions:
            self._nodes = []
            self._node_emb = np.zeros((0, 16), dtype=np.float32)
            self._adj = []
            self._avg_rewards = np.zeros(0, dtype=np.float32)
            return
        dim = len(sessions[0].embedding) if sessions[0].embedding is not None else 16
        embs = _l2_normalize_rows(
            np.vstack([_session_embedding(s, dim=dim) for s in sessions])
        )
        keep: list[int] = []
        adj: list[list[int]] = []
        rewards: list[float] = []
        for i in range(len(sessions)):
            e = embs[i]
            if keep:
                sims = embs[keep] @ e
                best = int(np.argmax(sims))
                if float(sims[best]) > 0.90:
                    continue
                nbrs = [
                    int(nb)
                    for nb in np.argsort(-sims, kind="stable")[: min(5, len(keep))]
                    if float(sims[nb]) >= 0.30
                ]
            else:
                nbrs = []
            node_idx = len(keep)
            adj.append([])
            for nb in nbrs:
                adj[node_idx].append(nb)
                adj[nb].append(node_idx)
            keep.append(i)
            rewards.append(1.0 if sessions[i].success else 0.2)
        self._nodes = [sessions[i] for i in keep]
        self._node_emb = embs[keep]
        self._adj = adj
        self._avg_rewards = np.asarray(rewards, dtype=np.float32)

    def _ppr_expand(self, seed_idxs: list[int], *, depth: int, max_iter: int = 10) -> dict[int, float]:
        if not seed_idxs or not self._nodes:
            return {}
        alpha = 1.0 / (1.0 + max(1, depth))
        n = len(self._nodes)
        p = np.zeros(n, dtype=np.float64)
        for s in seed_idxs:
            p[s] = 1.0 / len(seed_idxs)
        r = p.copy()
        for _ in range(max_iter):
            nxt = alpha * p
            for u in np.flatnonzero(r > 1e-12):
                nbrs = self._adj[int(u)]
                if nbrs:
                    share = (1.0 - alpha) * r[u] / len(nbrs)
                    for v in nbrs:
                        nxt[v] += share
                else:
                    nxt[u] += (1.0 - alpha) * r[u]
            r = nxt
        top_nodes = np.argsort(-r)[: max(20, len(seed_idxs) * 4)]
        return {int(idx): float(r[idx]) for idx in top_nodes if r[idx] > 0.0}

    def _retrieve_for_policy(
        self,
        policy: _HarnessPolicy,
        store,
        env: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
    ) -> dict:
        t0 = time.perf_counter()
        ranked_items: list[TrajectoryItem] = []
        if self._nodes and self._node_emb.shape[1] == len(np.asarray(query_emb).ravel()):
            qv = np.asarray(query_emb, dtype=np.float32).ravel()
            qn = float(np.linalg.norm(qv))
            if qn > 0:
                qv = qv / qn
            sims = self._node_emb @ qv
            order = np.argsort(-sims)
            seed_idxs = [
                int(i)
                for i in order
                if exclude_task_id is None or self._nodes[int(i)].task_id != exclude_task_id
            ][: min(5, policy.search_n)]
            ppr_scores = self._ppr_expand(seed_idxs, depth=policy.depth, max_iter=10)
            cand_idxs = [
                i
                for i in ppr_scores
                if exclude_task_id is None or self._nodes[i].task_id != exclude_task_id
            ]
            if cand_idxs:
                c_cos = np.array([float(sims[i]) for i in cand_idxs], dtype=float)
                c_ucb = np.array(
                    [float(self._avg_rewards[i]) + math.sqrt(math.log(2.0)) for i in cand_idxs],
                    dtype=float,
                )
                cos_n = (c_cos - c_cos.min()) / max(float(c_cos.max() - c_cos.min()), 1e-8)
                ucb_n = (c_ucb - c_ucb.min()) / max(float(c_ucb.max() - c_ucb.min()), 1e-8)
                blended = policy.w_ucb * ucb_n + (1.0 - policy.w_ucb) * cos_n
                top_order = np.argsort(-blended)[: policy.top_k]
                ranked_items = [self._nodes[cand_idxs[int(k)]] for k in top_order]

        if not ranked_items:
            seeds = store.vector_search(
                query_emb,
                env=env,
                col="task",
                top_n=policy.search_n,
                vthr=0.0,
                exclude_task_id=exclude_task_id,
                index_kind="hnsw",
            )
            sessions = store.join_fk_to_sessions(seeds)
            ranked_items = store.graph_expand(
                sessions, depth=policy.depth, fanout=3, direction="forward", mode="bfs"
            )[: policy.top_k]

        blocks = [
            f"[Retrieved Procedural Tip {idx}]\n{_render_full_trajectory(s, max_steps=20)}"
            for idx, s in enumerate(ranked_items, 1)
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "Retrieved procedural tips:\n\n" + "\n\n".join(blocks) if blocks else "",
            "retrieval_tokens": 0.0,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "policy": policy.name,
                "k": policy.top_k,
                "has_graph": True,
                "has_rerank": True,
                "has_neural_rerank": False,
                "has_filter": False,
                "has_insights": False,
                "has_compact": True,
                "n_llm": 0,
            },
        }

    def fit_from_matrix(
        self,
        dev_queries: Sequence[str],
        dev_embeddings: Sequence[np.ndarray | None],
        policy_qualities: np.ndarray,
    ) -> None:
        y = np.asarray(policy_qualities, dtype=float)
        if y.ndim != 2 or y.shape[1] != len(self.policies) or y.shape[0] == 0:
            raise ValueError(
                f"policy_qualities must have shape (N, {len(self.policies)})"
            )
        X = np.vstack(
            [self._featurize(qt, qe) for qt, qe in zip(dev_queries, dev_embeddings)]
        )
        d = X.shape[1]
        x_mean = X.mean(axis=0)
        y_mean = y.mean(axis=0)
        Xc = X - x_mean
        Yc = y - y_mean
        gram = Xc.T @ Xc + self.ridge_alpha * np.eye(d)
        self._weights = np.linalg.solve(gram, Xc.T @ Yc)
        self._bias = y_mean - x_mean @ self._weights
        self._default_idx = int(np.argmax(y_mean))

    def fit(
        self,
        store,
        env: str,
        *,
        dev_ids: Sequence[str] = (),
        task_texts: dict[str, str] | None = None,
        task_embs: dict[str, np.ndarray] | None = None,
        run_agent_fn=None,
        runtime_cfg=None,
        **kwargs,
    ) -> None:
        self._build_experience_graph(store, env)
        if not dev_ids or run_agent_fn is None or task_embs is None:
            return
        dev_texts = [(task_texts or {}).get(tid, tid) for tid in dev_ids]
        dev_embs = [task_embs.get(tid) for tid in dev_ids]
        pol_q = np.zeros((len(dev_ids), len(self.policies)), dtype=float)
        for pi, pol in enumerate(self.policies):
            for qi, tid in enumerate(dev_ids):
                prep = self._retrieve_for_policy(
                    pol, store, env, task_embs[tid], runtime_cfg=runtime_cfg
                )
                pol_q[qi, pi] = float(run_agent_fn(None, tid, prep)["quality"])
        self.fit_from_matrix(dev_texts, dev_embs, pol_q)

    def select_policy(
        self, query_text: str = "", query_emb: np.ndarray | None = None
    ) -> _HarnessPolicy:
        if self._weights is not None and self._bias is not None:
            feat = self._featurize(query_text, query_emb)
            if feat.shape[0] == self._weights.shape[0]:
                scores = feat @ self._weights + self._bias
                return self.policies[int(np.argmax(scores))]
        return self.policies[self._default_idx]

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        pol = self.select_policy(query_text, query_emb)
        return self._retrieve_for_policy(
            pol,
            store,
            env,
            query_emb,
            exclude_task_id=exclude_task_id,
            runtime_cfg=runtime_cfg,
        )


# ------------------------------------------------------------------ 5. EXG (Experience Graphs)


class EXGBaseline(BaseMemorySystem):
    """EXG (Jin et al., 2026): typed experience graph with ``contain``, ``similar_to``
    (online top-10 kNN), and ``fixed_by`` (failed attempt -> earliest later successful
    attempt of the same task) relations, scored by 0.8 * prompt_cos + 0.2 * failure_cos
    with fixed-warning-first hint ordering (no serving-time LLM).
    """

    name = "EXG"

    def __init__(
        self,
        top_k: int | None = None,
        seed_count: int = 16,
        depth: int = 1,
        fanout: int = 5,
        similar_k: int = 10,
        alpha: float = 0.8,
    ) -> None:
        self.top_k_override = top_k
        self.seed_count = int(seed_count)
        self.depth = int(depth)
        self.fanout = int(fanout)
        self.similar_k = int(similar_k)
        self.alpha = float(alpha)
        self._cases: list[TrajectoryItem] = []
        self._p_emb: np.ndarray = np.zeros((0, 16), dtype=np.float32)
        self._f_emb: np.ndarray = np.zeros((0, 16), dtype=np.float32)
        self._sim_adj: list[list[tuple[int, float]]] = []
        self._fixed_by: dict[int, int] = {}

    def fit(self, store, env: str, **kwargs) -> None:
        cases = sorted(store.list_train_sessions(env, limit=None), key=lambda s: s.item_id)
        self._cases = cases
        if not cases:
            self._p_emb = np.zeros((0, 16), dtype=np.float32)
            self._f_emb = np.zeros((0, 16), dtype=np.float32)
            self._sim_adj = []
            self._fixed_by = {}
            return
        dim = len(cases[0].embedding) if cases[0].embedding is not None else 16
        p = _l2_normalize_rows(np.vstack([_session_embedding(s, dim=dim) for s in cases]))
        f = np.zeros_like(p)
        for i, s in enumerate(cases):
            if not s.success:
                tail_obs = " ".join(
                    str(st.get("observation", "")) for st in s.steps[-2:]
                )
                f[i] = _hash_vec(f"final score {s.final_score}. {tail_obs}", dim=dim)
        # Online similar_to top-k edges
        n = len(cases)
        adj_map: list[dict[int, float]] = [{} for _ in range(n)]
        block = 512
        for i0 in range(0, n, block):
            i1 = min(n, i0 + block)
            sims = p[i0:i1] @ p[:i1].T
            for r, i in enumerate(range(i0, i1)):
                if i == 0:
                    continue
                row = sims[r, :i]
                for j in np.argsort(-row, kind="stable")[: self.similar_k]:
                    w = float(row[j])
                    adj_map[i][int(j)] = w
                    adj_map[int(j)][i] = w
        self._sim_adj = [
            sorted(a.items(), key=lambda x: (-x[1], x[0])) for a in adj_map
        ]
        # fixed_by: failed case -> earliest later successful case of same task
        by_task: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(cases):
            by_task[s.task_id].append(i)
        fixes: dict[int, int] = {}
        for idxs in by_task.values():
            for i in idxs:
                if cases[i].success:
                    continue
                later = [
                    j for j in idxs if cases[j].success and cases[j].item_id > cases[i].item_id
                ]
                if later:
                    fixes[i] = min(later, key=lambda j: cases[j].item_id)
        self._p_emb = p
        self._f_emb = f
        self._fixed_by = fixes

    def _edge_sim(self, a: int, b: int) -> float:
        w = self.alpha * float(self._p_emb[a] @ self._p_emb[b])
        if (not self._cases[a].success) and (not self._cases[b].success):
            w += (1.0 - self.alpha) * float(self._f_emb[a] @ self._f_emb[b])
        return w

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        t0 = time.perf_counter()
        cfg = _load_baseline_cfg(self.name, env)
        top_k = int(self.top_k_override if self.top_k_override is not None else cfg.get("default_k", 5))
        selected_cases: list[TrajectoryItem] = []

        if self._cases and self._p_emb.shape[1] == len(np.asarray(query_emb).ravel()):
            qv = np.asarray(query_emb, dtype=np.float32).ravel()
            qn = float(np.linalg.norm(qv))
            if qn > 0:
                qv = qv / qn
            rho0 = self._p_emb @ qv
            order = np.argsort(-rho0)
            seeds = [
                int(i)
                for i in order
                if exclude_task_id is None or self._cases[int(i)].task_id != exclude_task_id
            ][: self.seed_count]
            rho: dict[int, float] = {i: float(rho0[i]) for i in seeds}
            for s_idx in seeds:
                frontier = [s_idx]
                visited = {s_idx}
                for _ in range(self.depth):
                    nxt: list[int] = []
                    for u in frontier:
                        for v, _ in self._sim_adj[u][: self.fanout]:
                            if v in visited:
                                continue
                            visited.add(v)
                            nxt.append(v)
                            if exclude_task_id is None or self._cases[v].task_id != exclude_task_id:
                                sc = max(float(rho0[v]), float(rho0[s_idx]) + self._edge_sim(s_idx, v))
                                rho[v] = max(rho.get(v, -1e9), sc)
                        if u in self._fixed_by:
                            rep = self._fixed_by[u]
                            if exclude_task_id is None or self._cases[rep].task_id != exclude_task_id:
                                rho[rep] = max(rho.get(rep, -1e9), rho.get(u, float(rho0[u])))
                    frontier = nxt
            # Order: fixed warnings first, then their repairs, then by rho descending.
            fixed_warn = [i for i in rho if (not self._cases[i].success) and i in self._fixed_by]
            fixed_warn.sort(key=lambda i: -rho[i])
            ordered: list[int] = []
            seen: set[int] = set()
            for w_idx in fixed_warn:
                if w_idx not in seen:
                    ordered.append(w_idx)
                    seen.add(w_idx)
                rep_idx = self._fixed_by[w_idx]
                if rep_idx not in seen and rep_idx in rho:
                    ordered.append(rep_idx)
                    seen.add(rep_idx)
            for idx, _ in sorted(rho.items(), key=lambda kv: -kv[1]):
                if idx not in seen:
                    ordered.append(idx)
                    seen.add(idx)
            selected_cases = [self._cases[i] for i in ordered[:top_k]]

        if not selected_cases:
            seeds_fb = store.vector_search(
                query_emb, env=env, col="task", top_n=self.seed_count, vthr=0.0, exclude_task_id=exclude_task_id
            )
            selected_cases = store.join_fk_to_sessions(seeds_fb)[:top_k]

        blocks = [
            f"[EXG Case {idx} ({'Golden' if s.success else 'Warning'})]\n{_render_full_trajectory(s, max_steps=30)}"
            for idx, s in enumerate(selected_cases, 1)
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "\n\n".join(blocks),
            "retrieval_tokens": 0.0,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "k": top_k,
                "has_graph": True,
                "has_rerank": True,
                "has_neural_rerank": True,
                "has_filter": False,
                "has_insights": False,
                "has_compact": True,
                "n_llm": 0,
            },
        }


# ------------------------------------------------------------------ 6. G-Memory (bingreeky/GMemory @ 7b581c5)


class GMemoryBaseline(BaseMemorySystem):
    """G-Memory (Zhang et al., NeurIPS 2025; upstream ``bingreeky/GMemory`` @ 7b581c5).

    Three-tier hierarchical memory graph matching the exact Table 11 evaluation configuration:
      1. Task Graph (k=10, cosine >= 0.7) with hop-bounded BFS expansion from ``seed_nodes``.
      2. Trajectory Layer collecting top ``2 * top_k`` admissible successful trajectories,
         reranked in parallel by G-Memory's per-candidate generative importance LLM reranker
         (rating 1-10 over up to 3,000-char trajectory text).
      3. Insights Layer using G-Memory's anchor voting (4 positive + 2 negative anchors + query)
         rendering up to ``insight_topk=10`` insights alongside full trajectory cards.
    """

    name = "G-Memory"

    def __init__(
        self,
        top_k: int | None = None,
        seed_nodes: int | None = None,
        hop: int | None = None,
        insight_topk: int = 10,
        task_graph_k: int = 10,
        task_graph_thr: float = 0.7,
    ) -> None:
        self.top_k_override = top_k
        self.seed_nodes_override = seed_nodes
        self.hop_override = hop
        self.insight_topk = int(insight_topk)
        self.task_graph_k = int(task_graph_k)
        self.task_graph_thr = float(task_graph_thr)
        self._sessions: list[TrajectoryItem] = []
        self._embs: np.ndarray = np.zeros((0, 16), dtype=np.float32)
        self._task_adj: dict[str, list[str]] = {}
        self._task_to_idxs: dict[str, list[int]] = {}
        self._insights: list[dict] = []
        self._anchor_to_rules: dict[str, list[str]] = {}

    def fit(self, store, env: str, **kwargs) -> None:
        sessions = store.list_train_sessions(env, limit=None)
        self._sessions = sessions
        self._task_adj.clear()
        self._task_to_idxs.clear()
        self._insights.clear()
        self._anchor_to_rules.clear()
        if not sessions:
            self._embs = np.zeros((0, 16), dtype=np.float32)
            return

        dim = len(sessions[0].embedding) if sessions[0].embedding is not None else 16
        embs = _l2_normalize_rows(np.vstack([_session_embedding(s, dim=dim) for s in sessions]))
        self._embs = embs

        # Build deduplicated Task Graph (k=10, cosine >= 0.7) matching G-Memory TaskLayer.
        task_vecs: dict[str, np.ndarray] = {}
        for idx, s in enumerate(sessions):
            tm = (s.summary or s.text[:240]).strip() or f"task_{s.task_id}"
            self._task_to_idxs.setdefault(tm, []).append(idx)
            if tm not in task_vecs:
                task_vecs[tm] = embs[idx]
        t_names = list(task_vecs.keys())
        t_mat = _l2_normalize_rows(np.vstack([task_vecs[t] for t in t_names]))
        adj: dict[str, set[str]] = defaultdict(set)
        n_t = len(t_names)
        block = 512
        for i0 in range(0, n_t, block):
            i1 = min(n_t, i0 + block)
            sims = t_mat[i0:i1] @ t_mat.T
            for r, i in enumerate(range(i0, i1)):
                row = sims[r]
                row[i] = -2.0
                for j in np.argsort(-row)[: self.task_graph_k]:
                    if float(row[j]) >= self.task_graph_thr:
                        adj[t_names[i]].add(t_names[int(j)])
                        adj[t_names[int(j)]].add(t_names[i])
        self._task_adj = {k: sorted(v) for k, v in adj.items()}

        # Build Insights Layer anchored to positive/negative task nodes.
        by_task_main: dict[str, list[TrajectoryItem]] = defaultdict(list)
        for s in sessions:
            tm = (s.summary or s.text[:240]).strip() or f"task_{s.task_id}"
            by_task_main[tm].append(s)
        for tm, grp in list(by_task_main.items())[:64]:
            pos = [tm] if any(x.success for x in grp) else []
            neg = [tm] if any(not x.success for x in grp) else []
            best_s = next((x for x in grp if x.success), grp[0])
            acts = "; ".join(str(st.get("action", "")) for st in best_s.steps[:6] if st.get("action"))
            rule = f"For tasks like '{tm[:100]}': follow verified sequence ({acts or tm[:80]})."
            ins = {
                "rule": rule,
                "score": len(grp),
                "positive_correlation_tasks": pos,
                "negative_correlation_tasks": neg,
            }
            self._insights.append(ins)
            for anchor in pos + neg:
                self._anchor_to_rules.setdefault(anchor, []).append(rule)

    def _expand_task_graph(self, seed_tasks: list[str], hop: int) -> set[str]:
        visited = set(seed_tasks)
        q = deque((tm, 0) for tm in seed_tasks)
        while q:
            u, d = q.popleft()
            if d >= hop:
                continue
            for v in self._task_adj.get(u, ()):
                if v not in visited:
                    visited.add(v)
                    q.append((v, d + 1))
        return visited

    def _retrieve_insights(
        self, order: np.ndarray, query_text: str, exclude_task_id: int | None
    ) -> list[str]:
        if not self._insights or self.insight_topk <= 0:
            return []
        anchors: list[str] = []
        for label_val, k in ((True, 4), (False, 2)):
            cnt = 0
            for idx in order:
                s = self._sessions[int(idx)]
                if exclude_task_id is not None and s.task_id == exclude_task_id:
                    continue
                if bool(s.success) is label_val:
                    tm = (s.summary or s.text[:240]).strip() or f"task_{s.task_id}"
                    anchors.append(tm)
                    cnt += 1
                    if cnt >= k:
                        break
        anchors.append(query_text)
        scores: dict[str, int] = {}
        for a in anchors:
            for r in self._anchor_to_rules.get(a, ()):
                scores[r] = scores.get(r, 0) + 1
        if not scores:
            ranked = sorted(self._insights, key=lambda x: x.get("score", 0), reverse=True)
            return [x["rule"] for x in ranked[: self.insight_topk] if x.get("rule")]
        return [
            r for r, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        ][: self.insight_topk]

    def _llm_rerank(
        self,
        cands: list[TrajectoryItem],
        query_text: str,
        *,
        vllm_url: str,
        llm_model: str,
        api_key: str,
    ) -> tuple[list[TrajectoryItem], float]:
        """G-Memory's per-candidate generative importance reranker over 2*top_k candidates."""
        if not cands:
            return [], 0.0

        def _score_one(cand: TrajectoryItem) -> tuple[int, int]:
            traj = _render_full_trajectory(cand, max_steps=30)[:3000]
            prompt = (
                f"{GM_RERANK_SYSTEM}\n\n"
                + GM_RERANK_USER.format(query_scenario=query_text, trajectory=traj)
            )
            txt, tok = llm_operator_call(
                prompt,
                vllm_url=vllm_url,
                model=llm_model,
                api_key=api_key,
                max_tokens=16,
            )
            m = FIRST_INT_RE.search(txt or "")
            sc = int(m.group()) if m else 5
            return sc, int(tok)

        with ThreadPoolExecutor(max_workers=min(len(cands), 8)) as ex:
            results = list(ex.map(_score_one, cands))

        scores = [r[0] for r in results]
        total_tok = float(sum(r[1] for r in results))
        ranked = [c for _, c in sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)]
        return ranked, total_tok

    def retrieve(
        self,
        store,
        env: str,
        query_text: str,
        query_emb: np.ndarray,
        *,
        exclude_task_id: int | None = None,
        runtime_cfg=None,
        mode: str = "smoke",
    ) -> dict:
        t0 = time.perf_counter()
        cfg = _load_baseline_cfg(self.name, env)
        top_k = int(self.top_k_override if self.top_k_override is not None else cfg.get("default_k", 10))
        seed_nodes = int(
            self.seed_nodes_override if self.seed_nodes_override is not None else cfg.get("seed_nodes", 8)
        )
        hop = int(self.hop_override if self.hop_override is not None else cfg.get("hop", 2))
        k_s = 2 * top_k

        cands: list[TrajectoryItem] = []
        insights: list[str] = []
        if self._sessions and self._embs.shape[1] == len(np.asarray(query_emb).ravel()):
            qv = np.asarray(query_emb, dtype=np.float32).ravel()
            qn = float(np.linalg.norm(qv))
            if qn > 0:
                qv = qv / qn
            sims = self._embs @ qv
            order = np.argsort(-sims)

            # Step 1: Task Graph kNN seed tasks
            seed_tasks: list[str] = []
            seen_tasks: set[str] = set()
            for idx in order:
                s = self._sessions[int(idx)]
                if exclude_task_id is not None and s.task_id == exclude_task_id:
                    continue
                tm = (s.summary or s.text[:240]).strip() or f"task_{s.task_id}"
                if tm not in seen_tasks:
                    seen_tasks.add(tm)
                    seed_tasks.append(tm)
                    if len(seed_tasks) >= seed_nodes:
                        break

            # Step 2: hop-bounded Task Graph BFS expansion
            related_tasks = self._expand_task_graph(seed_tasks, hop)

            # Step 3: Collect top 2*top_k admissible successful trajectories (1 per task_main)
            cand_idxs: list[int] = []
            seen_sids: set[int] = set()
            for tm in related_tasks:
                for idx in self._task_to_idxs.get(tm, ()):
                    s = self._sessions[idx]
                    if s.item_id in seen_sids or not s.success:
                        continue
                    if exclude_task_id is not None and s.task_id == exclude_task_id:
                        continue
                    cand_idxs.append(idx)
                    seen_sids.add(s.item_id)
                    break
            if len(cand_idxs) < k_s:
                for idx in order:
                    ii = int(idx)
                    s = self._sessions[ii]
                    if s.item_id in seen_sids or not s.success:
                        continue
                    if exclude_task_id is not None and s.task_id == exclude_task_id:
                        continue
                    cand_idxs.append(ii)
                    seen_sids.add(s.item_id)
                    if len(cand_idxs) >= k_s:
                        break
            cand_idxs.sort(key=lambda i: float(sims[i]), reverse=True)
            cands = [self._sessions[i] for i in cand_idxs[:k_s]]
            insights = self._retrieve_insights(order, query_text, exclude_task_id)
        else:
            seeds_fb = store.vector_search(
                query_emb, env=env, col="task", top_n=max(16, k_s), vthr=0.0, exclude_task_id=exclude_task_id
            )
            cands = [s for s in store.join_fk_to_sessions(seeds_fb) if s.success][:k_s]

        vllm_url = runtime_cfg.vllm_url if (mode == "full" and runtime_cfg is not None) else ""
        llm_model = runtime_cfg.agent_model if runtime_cfg is not None else "Qwen/Qwen3.8-27B"
        api_key = runtime_cfg.agent_api_key if runtime_cfg is not None else ""

        ranked, ret_tokens = self._llm_rerank(
            cands, query_text, vllm_url=vllm_url, llm_model=llm_model, api_key=api_key
        )
        selected = ranked[:top_k]

        parts: list[str] = []
        if insights:
            ins_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(insights, 1))
            parts.append(GM_INSIGHT_HEADER + ins_txt)
        if selected:
            traj_txt = "\n\n".join(
                f"### Example {i}\n{_render_full_trajectory(s, max_steps=30)}"
                for i, s in enumerate(selected, 1)
            )
            parts.append(GM_SUCCESS_HEADER + traj_txt)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model, decoding_key = _model_and_decoding(runtime_cfg)
        return {
            "context": "\n\n".join(parts),
            "retrieval_tokens": ret_tokens,
            "retrieval_ms": elapsed_ms,
            "model": model,
            "decoding_key": decoding_key,
            "baseline_meta": {
                "name": self.name,
                "k": top_k,
                "seed_nodes": seed_nodes,
                "hop": hop,
                "n_rerank_calls": len(cands),
                "has_graph": True,
                "has_rerank": True,
                "has_neural_rerank": True,
                "has_filter": True,
                "has_insights": bool(insights),
                "has_compact": False,
                "n_llm": max(1, len(cands)),
            },
        }


def get_memory_baseline(name: str) -> BaseMemorySystem:
    systems = all_memory_baselines()
    if name not in systems:
        raise KeyError(f"unknown memory baseline: {name}")
    return systems[name]


def all_memory_baselines() -> dict[str, BaseMemorySystem]:
    return {
        "NoMemory": NoMemoryBaseline(),
        "MemP": MemPBaseline(),
        "ExpeL": ExpeLBaseline(),
        "A-MEM": AMEMBaseline(),
        "ExpHarness": ExpHarnessBaseline(),
        "EXG": EXGBaseline(),
        "G-Memory": GMemoryBaseline(),
    }
