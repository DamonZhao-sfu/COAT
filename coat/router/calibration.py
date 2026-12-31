from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from coat.router.predictors import SharedEnsemblePredictor

DEFAULT_LAMBDA_GRID = tuple(
    float(10.0**e) for e in np.round(np.arange(-3.0, 1.5001, 0.1), 2)
)


def compute_reference_costs(
    obs_raw_t: np.ndarray, obs_raw_l: np.ndarray
) -> dict[str, float]:
    """Compute reference scales (T_ref, L_ref) as means across candidate plans C
    and profiling queries (Paper Section 6.3, Eq. 6).
    """
    t_arr = np.asarray(obs_raw_t, dtype=float)
    l_arr = np.asarray(obs_raw_l, dtype=float)
    t_ref = float(np.mean(t_arr)) if t_arr.size else 1.0
    l_ref = float(np.mean(l_arr)) if l_arr.size else 1.0
    return {
        "T_ref": t_ref if math.isfinite(t_ref) and t_ref > 1e-8 else 1.0,
        "L_ref": l_ref if math.isfinite(l_ref) and l_ref > 1e-8 else 1.0,
    }


def deployment_cost(
    tokens: float | np.ndarray,
    latency: float | np.ndarray,
    ref_costs: dict[str, float],
    *,
    w_t: float = 0.5,
    w_l: float = 0.5,
):
    """Weighted normalized deployment cost D_lambda(T, L) (Paper Section 6.3, Eq. 8)."""
    return float(w_t) * (tokens / ref_costs["T_ref"]) + float(w_l) * (
        latency / ref_costs["L_ref"]
    )


def utility_matrix(
    pred: np.ndarray,
    lam: float,
    ref_costs: dict[str, float],
    *,
    w_t: float = 0.5,
    w_l: float = 0.5,
) -> np.ndarray:
    """Linear normalized utility score U_lambda(c, q) (Paper Section 6.3, Eq. 6).

    Predictions are [Q_hat, ln_T_hat, ln_L_hat]; log-scale costs are exponentiated
    back to original-scale tokens and latency before normalizing by (T_ref, L_ref).
    """
    q_hat = pred[..., 0]
    t_hat = np.exp(np.clip(pred[..., 1], -20.0, 20.0))
    l_hat = np.exp(np.clip(pred[..., 2], -20.0, 20.0))
    cost_term = deployment_cost(t_hat, l_hat, ref_costs, w_t=w_t, w_l=w_l)
    return q_hat - float(lam) * cost_term


def route_indices(
    pred: np.ndarray,
    lam: float,
    ref_costs: dict[str, float],
    *,
    w_t: float = 0.5,
    w_l: float = 0.5,
) -> np.ndarray:
    u = utility_matrix(pred, lam, ref_costs, w_t=w_t, w_l=w_l)
    return np.argmax(u, axis=-1)


def offline_replay_sweep(
    oof_pred: np.ndarray,
    obs_raw_q: np.ndarray,
    obs_raw_t: np.ndarray,
    obs_raw_l: np.ndarray,
    ref_costs: dict[str, float],
    lambdas: Sequence[float] = DEFAULT_LAMBDA_GRID,
    *,
    w_t: float = 0.5,
    w_l: float = 0.5,
) -> list[dict]:
    """Sweep lambda over OOF predictions and replay actual profiling metrics (Paper Eq. 7)."""
    n_q = oof_pred.shape[0]
    rows = []
    q_idx = np.arange(n_q)
    for lam in lambdas:
        chosen = route_indices(oof_pred, lam, ref_costs, w_t=w_t, w_l=w_l)
        q_bar = float(np.mean(obs_raw_q[q_idx, chosen]))
        t_bar = float(np.mean(obs_raw_t[q_idx, chosen]))
        l_bar = float(np.mean(obs_raw_l[q_idx, chosen]))
        cost_bar = float(
            deployment_cost(t_bar, l_bar, ref_costs, w_t=w_t, w_l=w_l)
        )
        rows.append(
            {
                "lambda": float(lam),
                "q": q_bar,
                "t": t_bar,
                "l": l_bar,
                "cost": cost_bar,
                "unique_plans": int(len(set(chosen.tolist()))),
            }
        )
    return rows


def select_table5_operating_point(
    frontier_points: Sequence[dict],
    q_target: float,
    ref_costs: dict[str, float],
    *,
    w_t: float = 0.5,
    w_l: float = 0.5,
) -> dict | None:
    """Select the lowest-cost feasible point on a TEST frontier under Eq. (8)
    with NO fallback: returns None (rendered as 'n/a') when q_target is unreachable.
    """
    feasible = [pt for pt in frontier_points if float(pt["q"]) >= q_target - 1e-12]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda pt: (
            float(deployment_cost(float(pt["t"]), float(pt["l"]), ref_costs, w_t=w_t, w_l=w_l)),
            -float(pt["q"]),
        ),
    )


def calibrate_lambda(
    sweep_rows: Sequence[dict],
    q_target: float,
    *,
    ref_costs: dict[str, float] | None = None,
    w_t: float = 0.5,
    w_l: float = 0.5,
    allow_fallback: bool = True,
) -> dict | None:
    """Pick trade-off weight lambda* minimizing D_lambda(T_bar, L_bar) subject to
    Q_bar >= Q_target (Paper Section 6.3, Eq. 8).
    """
    if not sweep_rows:
        raise ValueError("sweep_rows cannot be empty")
    if ref_costs is None:
        ref_costs = {
            "T_ref": max(float(np.mean([r["t"] for r in sweep_rows])), 1.0),
            "L_ref": max(float(np.mean([r["l"] for r in sweep_rows])), 1e-3),
        }

    def norm_cost(r: dict) -> float:
        return float(
            deployment_cost(r["t"], r["l"], ref_costs, w_t=w_t, w_l=w_l)
        )

    feasible = [r for r in sweep_rows if r["q"] >= q_target - 1e-12]
    if feasible:
        return min(feasible, key=lambda r: (norm_cost(r), -r["q"]))
    if not allow_fallback:
        return None
    return max(sweep_rows, key=lambda r: (r["q"], -norm_cost(r)))


class DynamicPlanRouter:
    def __init__(
        self,
        candidate_configs: Sequence[dict],
        plan_features: np.ndarray,
        predictor: SharedEnsemblePredictor,
        ref_costs: dict[str, float],
        lambda_star: float,
        *,
        w_t: float = 0.5,
        w_l: float = 0.5,
    ):
        self.candidate_configs = list(candidate_configs)
        self.plan_features = np.asarray(plan_features, dtype=float)
        self.predictor = predictor
        self.ref_costs = dict(ref_costs)
        self.lambda_star = float(lambda_star)
        self.w_t = float(w_t)
        self.w_l = float(w_l)

    def select(
        self, query_embedding: np.ndarray, *, lam: float | None = None
    ) -> tuple[int, dict, np.ndarray]:
        preds = self.predictor.predict_batch(self.plan_features, query_embedding)
        w = self.lambda_star if lam is None else float(lam)
        u = utility_matrix(
            preds, w, self.ref_costs, w_t=self.w_t, w_l=self.w_l
        )
        idx = int(np.argmax(u))
        return idx, self.candidate_configs[idx], preds[idx]
