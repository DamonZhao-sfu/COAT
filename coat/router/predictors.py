from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ("linear", "rbf_kernel", "mlp", "random_forest", "lightgbm")
METRIC_NAMES = ("quality", "ln_tokens", "ln_latency")


def _make_estimator(family: str, seed: int = 0, fast: bool = False):
    if family == "linear":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if family == "rbf_kernel":
        n_comp = 64 if fast else 256
        return make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=n_comp, random_state=seed),
            Ridge(alpha=5.0),
        )
    if family == "mlp":
        hidden = (32,) if fast else (64, 32)
        iters = 80 if fast else 250
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=hidden, max_iter=iters, alpha=1e-2, random_state=seed
            ),
        )
    n_jobs = max(1, int(os.environ.get("COAT_NUM_THREADS", "2")))
    if family == "random_forest":
        trees = 40 if fast else 150
        return RandomForestRegressor(
            n_estimators=trees,
            max_depth=10,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if family == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=60 if fast else 300,
            learning_rate=0.05,
            num_leaves=15 if fast else 31,
            min_child_samples=5 if fast else 20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
    raise ValueError(f"unknown predictor family: {family}")


def _convex_weights(oof_cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = oof_cols.shape[1]
    if k == 1:
        return np.array([1.0], dtype=float)

    def loss(w):
        pred = oof_cols @ w
        return float(np.mean((pred - y) ** 2)) + 1e-4 * float(np.sum(w**2))

    res = minimize(
        loss,
        np.ones(k, dtype=float) / k,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(w.sum())
    return w / s if s > 0 else np.ones(k, dtype=float) / k


def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(fn(a, b)[0])
    return v if math.isfinite(v) else 0.0


def evaluate_predictions(pred: np.ndarray, true: np.ndarray) -> dict:
    q_mae = float(np.mean(np.abs(pred[:, 0] - true[:, 0])))
    t_pred = np.exp(np.clip(pred[:, 1], -20.0, 20.0))
    t_true = np.exp(np.clip(true[:, 1], -20.0, 20.0))
    l_pred = np.exp(np.clip(pred[:, 2], -20.0, 20.0))
    l_true = np.exp(np.clip(true[:, 2], -20.0, 20.0))
    t_mape = float(
        np.mean(np.abs(np.exp(np.clip(pred[:, 1] - true[:, 1], -5.0, 5.0)) - 1.0))
        * 100.0
    )
    l_mape = float(
        np.mean(np.abs(np.exp(np.clip(pred[:, 2] - true[:, 2], -5.0, 5.0)) - 1.0))
        * 100.0
    )
    return {
        "quality": {
            "mae": round(q_mae, 4),
            "pearson_r": round(_safe_corr(pearsonr, pred[:, 0], true[:, 0]), 4),
            "spearman_rho": round(_safe_corr(spearmanr, pred[:, 0], true[:, 0]), 4),
        },
        "tokens": {
            "mape_pct": round(t_mape, 2),
            "pearson_r": round(_safe_corr(pearsonr, t_pred, t_true), 4),
            "spearman_rho": round(_safe_corr(spearmanr, t_pred, t_true), 4),
        },
        "latency": {
            "mape_pct": round(l_mape, 2),
            "pearson_r": round(_safe_corr(pearsonr, l_pred, l_true), 4),
            "spearman_rho": round(_safe_corr(spearmanr, l_pred, l_true), 4),
        },
    }


class SharedEnsemblePredictor:
    def __init__(
        self,
        families: Sequence[str] = FAMILIES,
        k_folds: int = 5,
        seed: int = 0,
        fast: bool = False,
    ):
        self.families = tuple(families)
        self.k_folds = int(k_folds)
        self.seed = int(seed)
        self.fast = bool(fast)
        self.weights: dict[str, np.ndarray] = {}
        self.models: dict[str, list] = {}
        self.family_metrics: dict[str, dict] = {}

    def fit(
        self,
        plan_features: np.ndarray,
        query_embeddings: np.ndarray,
        y_grid: np.ndarray,
    ) -> np.ndarray:
        n_q, n_c, _ = y_grid.shape
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n_q)
        fold_of = np.empty(n_q, dtype=int)
        for idx, q_idx in enumerate(perm):
            fold_of[q_idx] = idx % self.k_folds

        x_rows = np.empty(
            (n_q * n_c, plan_features.shape[1] + query_embeddings.shape[1]), dtype=float
        )
        y_rows = np.empty((n_q * n_c, 3), dtype=float)
        row_q = np.empty(n_q * n_c, dtype=int)
        pos = 0
        for qi in range(n_q):
            eq = query_embeddings[qi]
            for ci in range(n_c):
                x_rows[pos] = np.concatenate([plan_features[ci], eq])
                y_rows[pos] = y_grid[qi, ci]
                row_q[pos] = qi
                pos += 1

        oof_ens = np.zeros((n_q, n_c, 3), dtype=float)
        oof_by_family = {
            fam: np.zeros((n_q * n_c, 3), dtype=float) for fam in self.families
        }

        for m_idx, m_name in enumerate(METRIC_NAMES):
            oof_mat = np.zeros((n_q * n_c, len(self.families)), dtype=float)
            for f_idx, fam in enumerate(self.families):
                for fold in range(self.k_folds):
                    tr_mask = fold_of[row_q] != fold
                    va_mask = ~tr_mask
                    if not np.any(va_mask):
                        continue
                    est = _make_estimator(
                        fam, seed=self.seed + fold * 13 + m_idx, fast=self.fast
                    )
                    est.fit(x_rows[tr_mask], y_rows[tr_mask, m_idx])
                    preds = est.predict(x_rows[va_mask])
                    if m_idx == 0:
                        preds = np.clip(preds, 0.0, 1.0)
                    oof_mat[va_mask, f_idx] = preds
                    oof_by_family[fam][va_mask, m_idx] = preds

            w = _convex_weights(oof_mat, y_rows[:, m_idx])
            self.weights[m_name] = w
            ens_flat = oof_mat @ w
            if m_idx == 0:
                ens_flat = np.clip(ens_flat, 0.0, 1.0)
            oof_ens[:, :, m_idx] = ens_flat.reshape(n_q, n_c)

            fitted = []
            for f_idx, fam in enumerate(self.families):
                est = _make_estimator(fam, seed=self.seed + 100 + m_idx, fast=self.fast)
                est.fit(x_rows, y_rows[:, m_idx])
                fitted.append(est)
            self.models[m_name] = fitted

        for fam in self.families:
            self.family_metrics[fam] = evaluate_predictions(oof_by_family[fam], y_rows)
        self.family_metrics["ensemble"] = evaluate_predictions(
            oof_ens.reshape(n_q * n_c, 3), y_rows
        )
        return oof_ens

    def predict_batch(
        self, plan_features: np.ndarray, query_embedding: np.ndarray
    ) -> np.ndarray:
        n_c = plan_features.shape[0]
        x = np.hstack(
            [
                plan_features,
                np.broadcast_to(query_embedding, (n_c, query_embedding.shape[0])),
            ]
        )
        out = np.zeros((n_c, 3), dtype=float)
        for m_idx, m_name in enumerate(METRIC_NAMES):
            w = self.weights[m_name]
            preds = np.column_stack([est.predict(x) for est in self.models[m_name]])
            val = preds @ w
            if m_idx == 0:
                val = np.clip(val, 0.0, 1.0)
            out[:, m_idx] = val
        return out

    def evaluate_on_grid(
        self,
        plan_features: np.ndarray,
        query_embeddings: np.ndarray,
        y_grid: np.ndarray,
    ) -> dict[str, dict]:
        """Evaluate all five single-family refitted predictors and COAT (Ensemble)
        on held-out TEST tasks (Paper Table 6 & Section 7.4).
        """
        n_q, n_c, _ = y_grid.shape
        x_rows = np.empty(
            (n_q * n_c, plan_features.shape[1] + query_embeddings.shape[1]), dtype=float
        )
        y_rows = np.empty((n_q * n_c, 3), dtype=float)
        pos = 0
        for qi in range(n_q):
            eq = query_embeddings[qi]
            for ci in range(n_c):
                x_rows[pos] = np.concatenate([plan_features[ci], eq])
                y_rows[pos] = y_grid[qi, ci]
                pos += 1
        pred_by_fam = {
            fam: np.zeros((n_q * n_c, 3), dtype=float) for fam in self.families
        }
        pred_ens = np.zeros((n_q * n_c, 3), dtype=float)
        for m_idx, m_name in enumerate(METRIC_NAMES):
            w = self.weights[m_name]
            cols = np.column_stack(
                [est.predict(x_rows) for est in self.models[m_name]]
            )
            if m_idx == 0:
                cols = np.clip(cols, 0.0, 1.0)
            for f_idx, fam in enumerate(self.families):
                pred_by_fam[fam][:, m_idx] = cols[:, f_idx]
            ens = cols @ w
            if m_idx == 0:
                ens = np.clip(ens, 0.0, 1.0)
            pred_ens[:, m_idx] = ens
        metrics = {
            fam: evaluate_predictions(pred_by_fam[fam], y_rows)
            for fam in self.families
        }
        metrics["ensemble"] = evaluate_predictions(pred_ens, y_rows)
        return metrics

    def benchmark_serving_latency_ms(
        self, plan_features: np.ndarray, query_embedding: np.ndarray, n_iters: int = 50
    ) -> float:
        t0 = time.perf_counter()
        for _ in range(n_iters):
            self.predict_batch(plan_features, query_embedding)
        return (time.perf_counter() - t0) * 1000.0 / max(n_iters, 1)
