from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Observation:
    config: dict
    q: float
    t: float
    l: float
    q_se: float = 0.01
    t_se: float = 0.05
    l_se: float = 0.05
    complete: bool = True
    n_tasks: int = 100
    reused_tasks: int = 0
    channel: str = "init"


@dataclass(frozen=True)
class ObjectiveSpec:
    lo: tuple[float, float, float]
    span: tuple[float, float, float]

    @classmethod
    def from_observations(cls, obs: Sequence[Observation]) -> ObjectiveSpec:
        raw = np.array(
            [[o.q, -math.log(max(o.t, 1.0)), -math.log(max(o.l, 1e-3))] for o in obs],
            dtype=float,
        )
        lo = raw.min(axis=0)
        hi = raw.max(axis=0)
        span = np.maximum(hi - lo, np.array([0.05, 0.25, 0.25]))
        return cls(tuple(float(v) for v in lo), tuple(float(v) for v in span))

    def transform_point(
        self, q: float, t: float, l: float
    ) -> tuple[float, float, float]:
        vals = (float(q), -math.log(max(float(t), 1.0)), -math.log(max(float(l), 1e-3)))
        return tuple((vals[i] - self.lo[i]) / self.span[i] for i in range(3))

    def tensors(self, obs: Sequence[Observation]) -> tuple[torch.Tensor, torch.Tensor]:
        ys, vars_ = [], []
        for o in obs:
            ys.append(self.transform_point(o.q, o.t, o.l))
            vq = max((o.q_se / self.span[0]) ** 2, 1e-5)
            vt = max(((o.t_se / max(o.t, 1.0)) / self.span[1]) ** 2, 1e-5)
            vl = max(((o.l_se / max(o.l, 1e-3)) / self.span[2]) ** 2, 1e-5)
            vars_.append((vq, vt, vl))
        return torch.tensor(ys, dtype=torch.double), torch.tensor(
            vars_, dtype=torch.double
        )


def hypervolume_3d(
    points: Sequence[Sequence[float]], ref: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return 0.0
    r = np.asarray(ref, dtype=float)
    valid = pts[(pts > r).all(axis=1)]
    if len(valid) == 0:
        return 0.0
    from botorch.utils.multi_objective.box_decompositions.dominated import (
        DominatedPartitioning,
    )

    t_pts = torch.tensor(valid, dtype=torch.double)
    t_ref = torch.tensor(r, dtype=torch.double)
    return float(
        DominatedPartitioning(ref_point=t_ref, Y=t_pts).compute_hypervolume().item()
    )


NHVBounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def compute_nhv_bounds(
    obs_groups: Sequence[Sequence[Observation]],
) -> NHVBounds | None:
    """Compute shared min-max (Q, T, L) bounds across all completed plans in a comparison group."""
    comp = [o for group in obs_groups for o in group if o.complete]
    if not comp:
        return None
    qs = [float(o.q) for o in comp]
    ts = [float(o.t) for o in comp]
    ls = [float(o.l) for o in comp]
    return (
        (min(qs), max(qs)),
        (min(ts), max(ts)),
        (min(ls), max(ls)),
    )


def format_nhv_bounds(bounds: NHVBounds | None) -> dict[str, list[float]] | None:
    """Serialize NHVBounds into a JSON-friendly dictionary."""
    if bounds is None:
        return None
    return {
        "q": [round(bounds[0][0], 6), round(bounds[0][1], 6)],
        "t": [round(bounds[1][0], 2), round(bounds[1][1], 2)],
        "l": [round(bounds[2][0], 4), round(bounds[2][1], 4)],
    }


def normalized_hv(
    obs: Sequence[Observation],
    bounds: NHVBounds | None = None,
) -> float:
    comp = [o for o in obs if o.complete]
    if not comp:
        return 0.0
    raw = np.array([[o.q, -o.t, -o.l] for o in comp], dtype=float)
    if bounds is None:
        lo = raw.min(axis=0)
        hi = raw.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
    else:
        lo = np.array([bounds[0][0], -bounds[1][1], -bounds[2][1]], dtype=float)
        hi = np.array([bounds[0][1], -bounds[1][0], -bounds[2][0]], dtype=float)
        span = np.maximum(hi - lo, 1e-6)
    normed = np.clip((raw - lo) / span, 0.0, 1.0)
    return hypervolume_3d(normed, ref=(0.0, 0.0, 0.0))


def recompute_nhv_curve(
    obs: Sequence[Observation],
    curve: Sequence[dict],
    bounds: NHVBounds | None,
) -> list[dict]:
    """Recompute each step of an NHV curve under shared comparison-group bounds."""
    updated: list[dict] = []
    for idx, entry in enumerate(curve):
        n_eval = int(entry.get("eval", idx + 1))
        updated.append(
            {
                **entry,
                "nhv": round(normalized_hv(obs[:n_eval], bounds=bounds), 4),
            }
        )
    return updated


@torch.no_grad()
def score_qlognehvi(
    model,
    x_baseline: torch.Tensor,
    x_candidates: torch.Tensor,
    *,
    ref_point: tuple[float, float, float] = (-0.1, -0.1, -0.1),
    mc_samples: int = 32,
    seed: int = 0,
) -> list[float]:
    from botorch.acquisition.multi_objective.logei import (
        qLogNoisyExpectedHypervolumeImprovement,
    )
    from botorch.sampling.normal import SobolQMCNormalSampler

    if len(x_candidates) == 0:
        return []
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]), seed=seed)
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=list(ref_point),
        X_baseline=x_baseline,
        sampler=sampler,
        prune_baseline=True,
    )
    scores = []
    batch = 64
    for i in range(0, len(x_candidates), batch):
        xb = x_candidates[i : i + batch].unsqueeze(1)
        vals = acq(xb).reshape(-1).tolist()
        scores.extend(float(v) if math.isfinite(v) else -1e9 for v in vals)
    return scores


@torch.no_grad()
def score_qlognparego(
    model,
    x_baseline: torch.Tensor,
    x_candidates: torch.Tensor,
    *,
    seed: int = 0,
    mc_samples: int = 32,
) -> list[float]:
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization

    if len(x_candidates) == 0:
        return []
    gen = torch.Generator().manual_seed(seed)
    weights = torch.rand(3, generator=gen, dtype=torch.double)
    weights = weights / weights.sum()
    with torch.no_grad():
        pred_y = model.posterior(x_baseline).mean
    scalarization = get_chebyshev_scalarization(weights=weights, Y=pred_y)
    objective = GenericMCObjective(scalarization)
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]), seed=seed)
    acq = qLogNoisyExpectedImprovement(
        model=model,
        X_baseline=x_baseline,
        sampler=sampler,
        objective=objective,
        prune_baseline=True,
    )
    scores = []
    batch = 64
    for i in range(0, len(x_candidates), batch):
        xb = x_candidates[i : i + batch].unsqueeze(1)
        vals = acq(xb).reshape(-1).tolist()
        scores.extend(float(v) if math.isfinite(v) else -1e9 for v in vals)
    return scores
