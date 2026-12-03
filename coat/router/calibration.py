from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from coat.router.predictors import SharedEnsemblePredictor

DEFAULT_LAMBDA_GRID = tuple(
    float(10.0**e) for e in np.round(np.arange(-3.0, 1.5001, 0.1), 2)
)


def compute_utility_scales(
    oof_pred: np.ndarray, cand_se: np.ndarray
) -> dict[str, float]:
    pred = np.asarray(oof_pred, dtype=float)
    se = np.asarray(cand_se, dtype=float)
    scales: dict[str, float] = {}
    for idx, name in enumerate(("s_Q", "s_T", "s_L")):
        per_q_std = (
            np.std(pred[:, :, idx], axis=1)
            if pred.shape[1] > 1
            else np.zeros(pred.shape[0])
        )
        med_std = float(np.median(per_q_std)) if len(per_q_std) else 0.0
        med_se = float(np.median(se[:, idx])) if len(se) else 0.0
        s = max(
            med_std if math.isfinite(med_std) else 0.0,
            med_se if math.isfinite(med_se) else 0.0,
        )
        scales[name] = s if s > 1e-8 else 1.0
    return scales


def utility_matrix(
    pred: np.ndarray, lam: float, scales: dict[str, float]
) -> np.ndarray:
    q = pred[..., 0]
    ln_t = pred[..., 1]
    ln_l = pred[..., 2]
    cost_term = 0.5 * ln_t / scales["s_T"] + 0.5 * ln_l / scales["s_L"]
    return q / scales["s_Q"] - float(lam) * cost_term


def route_indices(pred: np.ndarray, lam: float, scales: dict[str, float]) -> np.ndarray:
    u = utility_matrix(pred, lam, scales)
    return np.argmax(u, axis=-1)


def offline_replay_sweep(
    oof_pred: np.ndarray,
    obs_raw_q: np.ndarray,
    obs_raw_t: np.ndarray,
    obs_raw_l: np.ndarray,
    scales: dict[str, float],
    lambdas: Sequence[float] = DEFAULT_LAMBDA_GRID,
) -> list[dict]:
    n_q = oof_pred.shape[0]
    rows = []
    q_idx = np.arange(n_q)
    for lam in lambdas:
        chosen = route_indices(oof_pred, lam, scales)
        q_bar = float(np.mean(obs_raw_q[q_idx, chosen]))
        t_bar = float(np.mean(obs_raw_t[q_idx, chosen]))
        l_bar = float(np.mean(obs_raw_l[q_idx, chosen]))
        rows.append(
            {
                "lambda": float(lam),
                "q": q_bar,
                "t": t_bar,
                "l": l_bar,
                "unique_plans": int(len(set(chosen.tolist()))),
            }
        )
    return rows


def calibrate_lambda(
    sweep_rows: Sequence[dict],
    q_target: float,
    *,
    anchor_t: float | None = None,
    anchor_l: float | None = None,
) -> dict:
    if not sweep_rows:
        raise ValueError("sweep_rows cannot be empty")
    t0 = (
        anchor_t
        if anchor_t and anchor_t > 0
        else float(np.mean([r["t"] for r in sweep_rows]))
    )
    l0 = (
        anchor_l
        if anchor_l and anchor_l > 0
        else float(np.mean([r["l"] for r in sweep_rows]))
    )

    def norm_cost(r: dict) -> float:
        return r["t"] / t0 + r["l"] / l0

    feasible = [r for r in sweep_rows if r["q"] >= q_target - 1e-12]
    if feasible:
        return min(feasible, key=lambda r: (norm_cost(r), -r["q"]))
    return max(sweep_rows, key=lambda r: (r["q"], -norm_cost(r)))


class DynamicPlanRouter:
    def __init__(
        self,
        candidate_configs: Sequence[dict],
        plan_features: np.ndarray,
        predictor: SharedEnsemblePredictor,
        scales: dict[str, float],
        lambda_star: float,
    ):
        self.candidate_configs = list(candidate_configs)
        self.plan_features = np.asarray(plan_features, dtype=float)
        self.predictor = predictor
        self.scales = dict(scales)
        self.lambda_star = float(lambda_star)

    def select(
        self, query_embedding: np.ndarray, *, lam: float | None = None
    ) -> tuple[int, dict, np.ndarray]:
        preds = self.predictor.predict_batch(self.plan_features, query_embedding)
        w = self.lambda_star if lam is None else float(lam)
        u = utility_matrix(preds, w, self.scales)
        idx = int(np.argmax(u))
        return idx, self.candidate_configs[idx], preds[idx]
