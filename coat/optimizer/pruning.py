from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from coat.grammar import lang as L
from coat.grammar import sampler as S
from coat.optimizer.acquisition import Observation


def stage1_pruning_funnel(max_ops: int | None = None) -> dict:
    """Compute Stage-1 grammar pruning funnel (Paper Section 5.2.1):
    unconstrained parameterized operator sequences (~8.25e30) -> canonical legal plans (~1.74e20).
    """
    table = S.size_table(max_ops=max_ops)
    single_struct = sum(r["structures_ordered"] for r in table if r["branches"] == 1)
    two_struct = sum(r["structures_ordered"] for r in table if r["branches"] == 2)
    single_configs = sum(r["configs_ordered"] for r in table if r["branches"] == 1)
    two_configs_ordered = sum(r["configs_ordered"] for r in table if r["branches"] == 2)
    canonical_plans = single_configs + two_configs_ordered // 2
    lim = L.MAX_OPS if max_ops is None else min(int(max_ops), L.MAX_OPS)

    # Unconstrained parameterized processing-operator choices per position * injection choices
    proc_choices = 0
    inject_choices = 0
    for im in L.IMPLS:
        max_cfg = max(
            math.prod(len(L.PARAMS[pn][0]) for pn in pnames) if pnames else 1
            for _, pnames in im.sig.values()
        )
        if im.op == L.INJECT:
            inject_choices += max_cfg
        else:
            proc_choices += max_cfg
    unconstrained_plan_configs = sum(proc_choices**m for m in range(1, lim + 1)) * inject_choices
    return {
        "max_ops": int(lim),
        "unconstrained_plan_configs": int(unconstrained_plan_configs),
        "legal_single_branch_structures": int(single_struct),
        "legal_two_branch_structures": int(two_struct),
        "legal_total_structures": int(single_struct + two_struct),
        "legal_ordered_plan_configs": int(single_configs + two_configs_ordered),
        "legal_canonical_plan_configs": int(canonical_plans),
        "legal_total_plan_configs": int(canonical_plans),
    }


def context_signature(
    task_id: str,
    serialized_context: str,
    model: str = "Qwen/Qwen3.8-27B",
    decoding_key: str = "temp=0.0,top_p=1.0",
) -> str:
    h = hashlib.sha256()
    h.update(task_id.encode("utf-8"))
    h.update(b"\0")
    h.update(serialized_context.encode("utf-8"))
    h.update(b"\0")
    h.update(model.encode("utf-8"))
    h.update(b"\0")
    h.update(decoding_key.encode("utf-8"))
    return h.hexdigest()


class MaterializationCache:
    def __init__(self):
        self._store: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        self.saved_tokens = 0.0
        self.saved_latency_s = 0.0

    def lookup(
        self,
        task_id: str,
        serialized_context: str,
        *,
        model: str = "Qwen/Qwen3.8-27B",
        decoding_key: str = "temp=0.0,top_p=1.0",
    ) -> dict | None:
        sig = context_signature(task_id, serialized_context, model, decoding_key)
        rec = self._store.get(sig)
        if rec is not None:
            self.hits += 1
            self.saved_tokens += float(rec.get("agent_tokens", rec.get("tokens", 0.0)))
            self.saved_latency_s += float(
                rec.get("agent_latency_s", rec.get("latency_s", 0.0))
            )
            return dict(rec)
        self.misses += 1
        return None

    def put(
        self,
        task_id: str,
        serialized_context: str,
        outcome: dict,
        *,
        model: str = "Qwen/Qwen3.8-27B",
        decoding_key: str = "temp=0.0,top_p=1.0",
    ) -> None:
        sig = context_signature(task_id, serialized_context, model, decoding_key)
        self._store.setdefault(sig, dict(outcome))

    def summary(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "saved_tokens": round(self.saved_tokens, 1),
            "saved_latency_s": round(self.saved_latency_s, 2),
        }


def should_early_prune(
    partial_q: Sequence[float],
    partial_t: Sequence[float],
    partial_l: Sequence[float],
    completed_observations: Sequence[Observation],
    *,
    n_total: int | None = None,
    min_frac: float = 0.5,
    z_score: float = 1.96,
) -> bool:
    n = len(partial_q)
    min_n = max(5, math.ceil(n_total * min_frac)) if n_total is not None else 5
    if n < min_n or not completed_observations:
        return False
    q_arr = np.asarray(partial_q, dtype=float)
    t_arr = np.asarray(partial_t, dtype=float)
    l_arr = np.asarray(partial_l, dtype=float)
    q_opt = float(q_arr.mean() + z_score * (q_arr.std(ddof=1) / math.sqrt(n)))
    t_opt = float(max(t_arr.mean() - z_score * (t_arr.std(ddof=1) / math.sqrt(n)), 1.0))
    l_opt = float(max(l_arr.mean() - z_score * (l_arr.std(ddof=1) / math.sqrt(n)), 0.1))
    for obs in completed_observations:
        if not obs.complete:
            continue
        if obs.q >= q_opt and obs.t <= t_opt and obs.l <= l_opt:
            if (obs.q > q_opt) or (obs.t < t_opt) or (obs.l < l_opt):
                return True
    return False
