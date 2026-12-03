from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from coat.optimizer.acquisition import Observation


def strict_front_2d(quality: np.ndarray, cost: np.ndarray) -> list[int]:
    n = len(quality)
    return [
        i
        for i in range(n)
        if not any(
            quality[j] >= quality[i]
            and cost[j] <= cost[i]
            and (quality[j] > quality[i] or cost[j] < cost[i])
            for j in range(n)
        )
    ]


def near_frontier_candidates(
    observations: Sequence[Observation],
    *,
    tau_q: float = 0.02,
    tau_c: float = 0.10,
    max_candidates: int | None = None,
) -> list[Observation]:
    complete = [o for o in observations if o.complete]
    if not complete:
        return list(observations)
    q = np.array([o.q for o in complete], dtype=float)
    d = np.array(
        [math.sqrt(max(o.t, 1.0) * max(o.l, 1e-3)) for o in complete], dtype=float
    )
    front = strict_front_2d(q, d)
    keep = [
        i
        for i in range(len(complete))
        if any(q[s] - q[i] <= tau_q and d[i] <= (1.0 + tau_c) * d[s] for s in front)
    ]
    keep.sort(key=lambda i: (-q[i], d[i], i))
    if max_candidates is not None:
        keep = keep[:max_candidates]
    return [complete[i] for i in keep]
