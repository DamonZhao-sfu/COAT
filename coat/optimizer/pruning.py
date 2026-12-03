from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from coat.grammar import lang as L
from coat.grammar import sampler as S
from coat.optimizer.acquisition import Observation


def stage1_pruning_funnel(max_ops: int | None = None) -> dict:
    table = S.size_table(max_ops=max_ops)
    single_struct = sum(r["structures_ordered"] for r in table if r["branches"] == 1)
    two_struct = sum(r["structures_ordered"] for r in table if r["branches"] == 2)
    total_struct = single_struct + two_struct
    total_plans = sum(r["configs_ordered"] for r in table)
    lim = L.MAX_OPS if max_ops is None else min(int(max_ops), L.MAX_OPS)
    n_impls = len(L.IMPLS) - 2
    raw_struct = sum(n_impls**m for m in range(1, lim + 1))
    return {
        "max_ops": int(lim),
        "unconstrained_impl_sequences_single_branch": int(raw_struct),
        "legal_single_branch_structures": int(single_struct),
        "legal_two_branch_structures": int(two_struct),
        "legal_total_structures": int(total_struct),
        "legal_total_plan_configs": int(total_plans),
    }


def context_signature(task_id: str, serialized_context: str) -> str:
    h = hashlib.sha256()
    h.update(task_id.encode("utf-8"))
    h.update(b"\0")
    h.update(serialized_context.encode("utf-8"))
    return h.hexdigest()


class MaterializationCache:
    def __init__(self):
        self._store: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        self.saved_tokens = 0.0
        self.saved_latency_s = 0.0

    def lookup(self, task_id: str, serialized_context: str) -> dict | None:
        sig = context_signature(task_id, serialized_context)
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

    def put(self, task_id: str, serialized_context: str, outcome: dict) -> None:
        sig = context_signature(task_id, serialized_context)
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
    z_score: float = 1.96,
) -> bool:
    n = len(partial_q)
    if n < 5 or not completed_observations:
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
