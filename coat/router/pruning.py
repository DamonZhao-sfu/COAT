from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from coat.optimizer.acquisition import Observation


def strict_front_3d(
    quality: np.ndarray, tokens: np.ndarray, latency: np.ndarray
) -> list[int]:
    n = len(quality)
    return [
        i
        for i in range(n)
        if not any(
            quality[j] >= quality[i]
            and tokens[j] <= tokens[i]
            and latency[j] <= latency[i]
            and (
                quality[j] > quality[i]
                or tokens[j] < tokens[i]
                or latency[j] < latency[i]
            )
            for j in range(n)
        )
    ]


def near_frontier_candidates(
    observations: Sequence[Observation],
    *,
    eps_q: float = 0.02,
    eps_c: float = 0.25,
    max_candidates: int | None = None,
) -> list[Observation]:
    """Build relaxed 3D near-frontier candidate pool C per Paper Section 6.2.1 (Eq. 5)."""
    eq = float(eps_q)
    ec = float(eps_c)
    complete = [o for o in observations if o.complete]
    if not complete:
        return list(observations)
    q = np.array([o.q for o in complete], dtype=float)
    t = np.array([max(o.t, 1.0) for o in complete], dtype=float)
    l = np.array([max(o.l, 1e-3) for o in complete], dtype=float)
    front = strict_front_3d(q, t, l)
    if math.isinf(eq) and math.isinf(ec):
        keep = list(range(len(complete)))
    else:
        keep = [
            i
            for i in range(len(complete))
            if any(
                (q[v] - q[i] <= eq + 1e-12)
                and (math.isinf(ec) or t[i] <= (1.0 + ec) * t[v] + 1e-12)
                and (math.isinf(ec) or l[i] <= (1.0 + ec) * l[v] + 1e-12)
                for v in front
            )
        ]
    keep.sort(key=lambda i: (-q[i], t[i], l[i], i))
    if max_candidates is not None:
        keep = keep[:max_candidates]
    return [complete[i] for i in keep]
