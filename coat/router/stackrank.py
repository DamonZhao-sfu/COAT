from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

PCA_DIMS_V2 = 32
GAMMA_WITHIN_V2 = 1.0
MIN_STACK_WEIGHT = 0.03
KAPPA_ANOVA_CAP = 1.5
METRIC_NAMES = ("quality", "ln_tokens", "ln_latency")

COST_BASE_NAMES = (
    "krr_rbf",
    "krr_mat12",
    "krr_sharp",
    "krr_log_huber",
    "lgbm_main",
    "lgbm_huber",
    "lgbm_pure",
    "xgb_main",
    "xgb_huber",
    "et_rich",
    "qdeb_lgbm",
)
Q_BIN_NAMES = COST_BASE_NAMES
Q_CONT_NAMES = (
    "krr_rbf",
    "krr_mat12",
    "krr_sharp",
    "lgbm_main",
    "lgbm_pure",
    "xgb_main",
    "et_rich",
    "qdeb_lgbm",
)


def _build_multi_query_groups(T_ids: list[str]) -> list[np.ndarray]:
    by_q: dict[str, list[int]] = defaultdict(list)
    for idx, tid in enumerate(T_ids):
        by_q[tid].append(idx)
    return [np.asarray(idxs, dtype=int) for idxs in by_q.values() if len(idxs) >= 2]


def _tanimoto_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    mn = np.minimum(A[:, None, :], B[None, :, :]).sum(-1)
    mx = np.maximum(A[:, None, :], B[None, :, :]).sum(-1)
    return mn / np.maximum(mx, 1e-12)


def _sq_dist_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _fit_mape_shift(pred: np.ndarray, y: np.ndarray) -> float:
    res = minimize(
        lambda bb: float(
            np.mean(np.abs(np.exp(np.clip(pred + bb[0] - y, -5.0, 5.0)) - 1.0))
        ),
        np.array([0.0]),
        method="L-BFGS-B",
        bounds=[(-0.40, 0.40)],
    )
    return float(res.x[0])


def _fit_dual_stack_v2(
    oof_mat: np.ndarray,
    y_true: np.ndarray,
    groups: list[np.ndarray],
    is_cls: bool,
    is_cost: bool,
    gamma_within: float = GAMMA_WITHIN_V2,
    min_w: float = MIN_STACK_WEIGHT,
) -> tuple[np.ndarray, float]:
    k = oof_mat.shape[1]
    y_f = y_true.astype(float)
    if k == 1:
        b = _fit_mape_shift(oof_mat[:, 0], y_f) if is_cost else 0.0
        return np.array([1.0], dtype=float), b

    if groups:
        idx_cat = np.concatenate(groups)
        g_sizes = np.array([len(g) for g in groups], dtype=int)
        g_ids = np.repeat(np.arange(len(groups)), g_sizes)
        y_g = y_f[idx_cat]
        o_g = oof_mat[idx_cat]
        y_c = y_g - (np.bincount(g_ids, weights=y_g) / g_sizes)[g_ids]
        o_c = np.empty_like(o_g)
        for col in range(k):
            o_c[:, col] = (
                o_g[:, col] - (np.bincount(g_ids, weights=o_g[:, col]) / g_sizes)[g_ids]
            )
        y_var_w = float(np.mean(y_c**2)) + 1e-8
    else:
        y_c, o_c, y_var_w = None, None, 1.0

    y_var_g = float(np.var(y_f)) + 1e-8

    if is_cost:

        def obj_cost(params):
            w, b = params[:k], params[k]
            pr = oof_mat @ w
            mape = float(
                np.mean(np.abs(np.exp(np.clip(pr + b - y_f, -5.0, 5.0)) - 1.0))
            )
            g_mse = float(np.mean((pr - y_f) ** 2)) / y_var_g
            w_mse = (
                float(np.mean((o_c @ w - y_c) ** 2)) / y_var_w
                if o_c is not None
                else 0.0
            )
            return (
                mape
                + 0.15 * g_mse
                + gamma_within * 0.12 * w_mse
                + 0.002 * float(np.sum(w**2))
            )

        p0 = np.concatenate([np.ones(k) / k, [0.0]])
        bounds = [(0.0, 1.0)] * k + [(-0.35, 0.35)]
        res = minimize(
            obj_cost,
            p0,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0},
            options={"ftol": 1e-8, "maxiter": 400},
        )
        w = np.clip(res.x[:k], 0.0, 1.0)
    else:

        def obj_q(w):
            p = oof_mat @ w
            if is_cls:
                pc = np.clip(p, 1e-6, 1.0 - 1e-6)
                g_norm = (
                    float(-np.mean(y_f * np.log(pc) + (1.0 - y_f) * np.log(1.0 - pc)))
                    / 0.35
                )
            else:
                g_norm = float(np.mean((p - y_f) ** 2)) / y_var_g
            w_norm = (
                float(np.mean((o_c @ w - y_c) ** 2)) / y_var_w
                if o_c is not None
                else 0.0
            )
            return g_norm + gamma_within * w_norm + 0.002 * float(np.sum(w**2))

        res = minimize(
            obj_q,
            np.ones(k) / k,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"ftol": 1e-9, "maxiter": 400},
        )
        w = np.clip(res.x, 0.0, 1.0)

    w /= max(w.sum(), 1e-12)
    if min_w > 0.0:
        w = np.where(w >= min_w, w, 0.0)
        if w.sum() < 1e-9:
            w = np.zeros(k, dtype=float)
            w[int(np.argmax(res.x[:k]))] = 1.0
        else:
            w /= w.sum()
    b = _fit_mape_shift(oof_mat @ w, y_f) if is_cost else 0.0
    return w, b


def _compute_plan_eb(
    pi: np.ndarray, y: np.ndarray, cr: np.ndarray, Kp_tan: np.ndarray, n_plans: int
) -> tuple[np.ndarray, np.ndarray]:
    n_p = np.bincount(pi, minlength=n_plans).astype(np.float64)
    sum_y = np.stack(
        [np.bincount(pi, weights=y[:, j], minlength=n_plans) for j in range(3)], axis=1
    )
    sum_cr = np.bincount(pi, weights=cr, minlength=n_plans)

    glob_mu = y.mean(axis=0)
    glob_med = np.median(y, axis=0)
    glob_sd = np.maximum(y.std(axis=0), 1e-4)
    glob_cr = float(cr.mean())

    raw_mu = np.where(
        n_p[:, None] > 0, sum_y / np.maximum(n_p[:, None], 1.0), glob_mu[None, :]
    )
    raw_cr = np.where(n_p > 0, sum_cr / np.maximum(n_p, 1.0), glob_cr)
    raw_med = np.tile(glob_med, (n_plans, 1))
    raw_sd = np.tile(glob_sd, (n_plans, 1))
    for p in range(n_plans):
        idx = np.where(pi == p)[0]
        if len(idx) >= 2:
            raw_med[p] = np.median(y[idx], axis=0)
            raw_sd[p] = np.maximum(y[idx].std(axis=0), 1e-4)
        elif len(idx) == 1:
            raw_med[p] = y[idx[0]]

    W = (Kp_tan**4) * n_p[None, :]
    np.fill_diagonal(W, 0.0)
    w_sum = W.sum(axis=1, keepdims=True)
    tan_mu = np.where(
        w_sum > 1e-9, (W @ raw_mu) / np.maximum(w_sum, 1e-9), glob_mu[None, :]
    )
    tan_med = np.where(
        w_sum > 1e-9, (W @ raw_med) / np.maximum(w_sum, 1e-9), glob_med[None, :]
    )
    tan_cr = np.where(
        w_sum[:, 0] > 1e-9, (W @ raw_cr) / np.maximum(w_sum[:, 0], 1e-9), glob_cr
    )

    eb12 = (n_p[:, None] * raw_mu + 12.0 * tan_mu) / (n_p[:, None] + 12.0)
    eb40 = (n_p[:, None] * raw_mu + 40.0 * tan_mu) / (n_p[:, None] + 40.0)
    med12 = (n_p[:, None] * raw_med + 12.0 * tan_med) / (n_p[:, None] + 12.0)
    cr12 = (n_p * raw_cr + 12.0 * tan_cr) / (n_p + 12.0)
    sd12 = (n_p[:, None] * raw_sd + 10.0 * glob_sd[None, :]) / (n_p[:, None] + 10.0)
    return np.hstack([eb12, eb40, med12[:, 1:3], sd12, cr12[:, None]]), eb12


class _NWPrecomputed:
    def __init__(
        self,
        En_trq: np.ndarray,
        inv_trq: np.ndarray,
        tr_pi: np.ndarray,
        y_tr: np.ndarray,
        eb12: np.ndarray,
        Kp_tan: np.ndarray,
        med_d: float,
    ):
        self.med_d = max(med_d, 1e-4)
        r_tr = y_tr - eb12[tr_pi]
        n_utrq = len(En_trq)
        n_plans = Kp_tan.shape[0]
        self.cnt_trq = np.bincount(inv_trq, minlength=n_utrq).astype(np.float64)
        self.sum_r_trq = np.stack(
            [
                np.bincount(inv_trq, weights=r_tr[:, j], minlength=n_utrq)
                for j in range(3)
            ],
            axis=1,
        )
        K_p_pw = 0.15 + 0.85 * (Kp_tan**3)
        cnt_qp = np.zeros((n_utrq, n_plans), dtype=np.float64)
        np.add.at(cnt_qp, (inv_trq, tr_pi), 1.0)
        sum_r_qp = np.zeros((3, n_utrq, n_plans), dtype=np.float64)
        for j in range(3):
            np.add.at(sum_r_qp[j], (inv_trq, tr_pi), r_tr[:, j])
        self.w_cnt_qp = cnt_qp @ K_p_pw.T
        self.w_sum_qp = np.stack([sum_r_qp[j] @ K_p_pw.T for j in range(3)], axis=0)

    def transform_queries(
        self,
        C_uq: np.ndarray,
        cand_pi: np.ndarray | None = None,
        target_inv_q: np.ndarray | None = None,
        target_pi: np.ndarray | None = None,
    ):
        D_uq = np.maximum(1.0 - C_uq, 0.0)
        part_c = np.sort(C_uq, axis=1)
        geom_uq = np.stack(
            [part_c[:, -1], part_c[:, -5:].mean(axis=1), part_c[:, -15:].mean(axis=1)],
            axis=1,
        )

        nw_q_list = []
        for bw in (1.5, 5.0, 15.0):
            lg = -bw * D_uq / self.med_d
            lg -= lg.max(axis=1, keepdims=True)
            w = np.exp(np.clip(lg, -40.0, 0.0))
            den = (w @ self.cnt_trq)[:, None] + 1e-9
            nw_q_list.append((w @ self.sum_r_trq) / den)
        nw_q_uq = np.hstack(nw_q_list)

        nw_qp_all = []
        for bw in (2.0, 8.0):
            lg = -bw * D_uq / self.med_d
            lg -= lg.max(axis=1, keepdims=True)
            w = np.exp(np.clip(lg, -40.0, 0.0))
            den_qp = w @ self.w_cnt_qp + 1e-9
            num_qp = np.stack([w @ self.w_sum_qp[j] for j in range(3)], axis=-1)
            nw_qp_all.append(num_qp / den_qp[:, :, None])

        if cand_pi is not None:
            return [
                np.hstack(
                    [nw_q_uq, nw_qp_all[0][:, cpi, :], nw_qp_all[1][:, cpi, :], geom_uq]
                )
                for cpi in cand_pi
            ]
        return np.hstack(
            [
                nw_q_uq[target_inv_q],
                nw_qp_all[0][target_inv_q, target_pi],
                nw_qp_all[1][target_inv_q, target_pi],
                geom_uq[target_inv_q],
            ]
        )


def _inner_oof_eb_nw(
    En: np.ndarray,
    qt: np.ndarray,
    pt: np.ndarray,
    y_tr: np.ndarray,
    cr_tr: np.ndarray,
    T_ids_tr: list[str],
    Kp_tan: np.ndarray,
    n_plans: int,
    med_d: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, _NWPrecomputed]:
    uniq_q = sorted(set(T_ids_tr))
    n_in = min(5, max(1, len(uniq_q)))
    perm = np.random.default_rng(123).permutation(len(uniq_q))
    in_fold = {uniq_q[idx]: int(k % n_in) for k, idx in enumerate(perm)}

    tr_eb = np.zeros((len(qt), 12), dtype=np.float64)
    tr_nw = np.zeros((len(qt), 18), dtype=np.float64)
    if n_in >= 2:
        for inf in range(n_in):
            itr = np.array(
                [i for i, t in enumerate(T_ids_tr) if in_fold[t] != inf], dtype=int
            )
            iva = np.array(
                [i for i, t in enumerate(T_ids_tr) if in_fold[t] == inf], dtype=int
            )
            if len(itr) == 0 or len(iva) == 0:
                continue
            pmat_i, eb12_i = _compute_plan_eb(
                pt[itr], y_tr[itr], cr_tr[itr], Kp_tan, n_plans
            )
            tr_eb[iva] = pmat_i[pt[iva]]
            u_trq, inv_trq = np.unique(qt[itr], return_inverse=True)
            u_vaq, inv_vaq = np.unique(qt[iva], return_inverse=True)
            nw_i = _NWPrecomputed(
                En[u_trq], inv_trq, pt[itr], y_tr[itr], eb12_i, Kp_tan, med_d
            )
            C_va = np.clip(En[u_vaq] @ En[u_trq].T, -1.0, 1.0)
            tr_nw[iva] = nw_i.transform_queries(
                C_va, target_inv_q=inv_vaq, target_pi=pt[iva]
            )

    full_pmat, full_eb12 = _compute_plan_eb(pt, y_tr, cr_tr, Kp_tan, n_plans)
    u_full_q, inv_full_q = np.unique(qt, return_inverse=True)
    full_nw = _NWPrecomputed(
        En[u_full_q], inv_full_q, pt, y_tr, full_eb12, Kp_tan, med_d
    )
    if n_in < 2:
        tr_eb = full_pmat[pt]
    return tr_eb, tr_nw, full_pmat, full_nw


def _fit_query_kernel_params(En_trq: np.ndarray, Q_ex_trq: np.ndarray) -> dict:
    sub_e = En_trq[: min(500, len(En_trq))]
    D_sub = np.maximum(1.0 - np.clip(sub_e @ sub_e.T, -1.0, 1.0), 0.0)
    med_d = float(np.median(D_sub[D_sub > 1e-9])) if np.any(D_sub > 1e-9) else 0.1
    mu_ex = Q_ex_trq.mean(axis=0)
    sd_ex = np.maximum(Q_ex_trq.std(axis=0), 1e-6)
    return {"med_d": max(med_d, 1e-4), "mu_ex": mu_ex, "sd_ex": sd_ex}


def _eval_query_kernel(
    C_cos: np.ndarray,
    Z_ex_a: np.ndarray,
    Z_ex_b: np.ndarray,
    med_d: float,
    kind: str,
    bw_mult: float = 1.5,
    ex_w: float = 0.15,
) -> np.ndarray:
    s = np.maximum(1.0 - C_cos, 0.0) / med_d
    if kind == "rbf":
        Kq_emb = np.exp(-bw_mult * s)
    elif kind == "matern12":
        Kq_emb = np.exp(-bw_mult * np.sqrt(s))
    elif kind == "multiscale":
        Kq_emb = (
            0.35 * np.exp(-0.5 * s)
            + 0.40 * np.exp(-2.0 * s)
            + 0.25 * np.exp(-1.5 * np.sqrt(s))
        )
    else:
        raise ValueError(kind)
    if ex_w > 0.0:
        d2 = _sq_dist_matrix(Z_ex_a, Z_ex_b) / Z_ex_a.shape[1]
        Kq_ex = np.exp(-0.5 * np.sqrt(d2)) if kind == "matern12" else np.exp(-0.5 * d2)
        return (1.0 - ex_w) * Kq_emb + ex_w * Kq_ex
    return Kq_emb


class _ProductKRRModel:
    def __init__(
        self,
        kind: str,
        bw_mult: float,
        delta_p: float,
        a_q: float,
        a_p: float,
        a_qp: float,
        alpha: float,
        mode: str = "l2",
        huber_delta: float = 0.30,
    ):
        self.kind, self.bw_mult, self.delta_p = kind, bw_mult, delta_p
        self.a_q, self.a_p, self.a_qp, self.alpha = a_q, a_p, a_qp, alpha
        self.mode, self.huber_delta = mode, huber_delta

    def fit(
        self,
        Kq_uu: np.ndarray,
        inv_trq: np.ndarray,
        pt: np.ndarray,
        Kp_tan: np.ndarray,
        y_mat: np.ndarray,
    ):
        n_plans = Kp_tan.shape[0]
        self.Kp = (1.0 - self.delta_p) * Kp_tan + self.delta_p * np.eye(n_plans)
        Kq_tt = Kq_uu[np.ix_(inv_trq, inv_trq)]
        Kp_tt = self.Kp[np.ix_(pt, pt)]
        K_base = self.a_q * Kq_tt + self.a_p * Kp_tt + self.a_qp * (Kq_tt * Kp_tt)

        m_out = y_mat.shape[1]
        K_reg = K_base.copy()
        K_reg[np.diag_indices_from(K_reg)] += self.alpha
        y_mu = y_mat.mean(axis=0)
        dual = cho_solve(
            cho_factor(K_reg, lower=True, check_finite=False),
            y_mat - y_mu,
            check_finite=False,
        )

        if self.mode == "huber":
            for j in range(m_out):
                yj = y_mat[:, j]
                dj = dual[:, j].copy()
                muj = float(np.median(yj))
                for _ in range(3):
                    resid = yj - (K_base @ dj + muj)
                    w = np.where(
                        np.abs(resid) <= self.huber_delta,
                        1.0,
                        self.huber_delta / np.maximum(np.abs(resid), 1e-8),
                    )
                    muj = float(np.sum(w * (yj - K_base @ dj)) / np.sum(w))
                    Kw = K_base.copy()
                    Kw[np.diag_indices_from(Kw)] += self.alpha / np.maximum(w, 1e-4)
                    dj = cho_solve(
                        cho_factor(Kw, lower=True, check_finite=False),
                        yj - muj,
                        check_finite=False,
                    )
                dual[:, j] = dj
                y_mu[j] = muj
        elif self.mode == "logistic":
            for j in range(m_out):
                yj = (y_mat[:, j] > 0.5).astype(np.float64)
                p_bar = np.clip(yj.mean(), 1e-4, 1.0 - 1e-4)
                bj = float(np.log(p_bar / (1.0 - p_bar)))
                dj = np.zeros(len(pt), dtype=np.float64)
                for _ in range(5):
                    eta = np.clip(K_base @ dj + bj, -12.0, 12.0)
                    p = 1.0 / (1.0 + np.exp(-eta))
                    w = np.maximum(p * (1.0 - p), 1e-4)
                    z = eta + (yj - p) / w
                    bj = float(np.sum(w * (z - K_base @ dj)) / np.sum(w))
                    Kw = K_base.copy()
                    Kw[np.diag_indices_from(Kw)] += (self.alpha * 1.5) / w
                    dj = cho_solve(
                        cho_factor(Kw, lower=True, check_finite=False),
                        z - bj,
                        check_finite=False,
                    )
                dual[:, j] = dj
                y_mu[j] = bj

        n_utrq = Kq_uu.shape[0]
        self.y_mu = y_mu
        self.m_out = m_out
        self.dual_by_q = np.stack(
            [
                np.bincount(inv_trq, weights=dual[:, j], minlength=n_utrq)
                for j in range(m_out)
            ],
            axis=1,
        )
        self.dual_by_p = np.stack(
            [
                np.bincount(pt, weights=dual[:, j], minlength=n_plans)
                for j in range(m_out)
            ],
            axis=1,
        )
        self.dual_qp = np.zeros((n_utrq, n_plans, m_out), dtype=np.float64)
        for j in range(m_out):
            np.add.at(self.dual_qp[:, :, j], (inv_trq, pt), dual[:, j])
        return self

    def predict_rows(
        self, Kq_vt_uq: np.ndarray, inv_vq: np.ndarray, pv: np.ndarray
    ) -> np.ndarray:
        q_part = self.a_q * (Kq_vt_uq @ self.dual_by_q)[inv_vq]
        p_part = self.a_p * (self.Kp @ self.dual_by_p)[pv]
        inter = np.zeros((len(pv), self.m_out), dtype=np.float64)
        for j in range(self.m_out):
            M_qp = (Kq_vt_uq @ self.dual_qp[:, :, j]) @ self.Kp.T
            inter[:, j] = M_qp[inv_vq, pv]
        out = self.y_mu + q_part + p_part + self.a_qp * inter
        if self.mode == "logistic":
            out = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))
        return out

    def predict_grid(self, Kq_ut_uq: np.ndarray, cand_pi: np.ndarray) -> np.ndarray:
        n_q = Kq_ut_uq.shape[0]
        n_c = len(cand_pi)
        Kp_c = self.Kp[cand_pi]
        q_part = self.a_q * (Kq_ut_uq @ self.dual_by_q)
        p_part = self.a_p * (Kp_c @ self.dual_by_p)
        out = np.zeros((n_q, n_c, self.m_out), dtype=np.float64)
        for j in range(self.m_out):
            inter_j = (Kq_ut_uq @ self.dual_qp[:, :, j]) @ Kp_c.T
            out[:, :, j] = (
                self.y_mu[j]
                + q_part[:, j : j + 1]
                + p_part[None, :, j]
                + self.a_qp * inter_j
            )
        if self.mode == "logistic":
            out = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))
        return out


def _fit_tree_learner(
    name: str,
    j: int,
    is_cls: bool,
    X_tr: np.ndarray,
    Xp_tr: np.ndarray,
    y_tr: np.ndarray,
    resid_tr: np.ndarray | None,
    seed: int,
):
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    is_cost = j > 0
    n_s = len(y_tr)
    min_leaf_25 = min(25, max(2, n_s // 10))
    min_leaf_35 = min(35, max(2, n_s // 8))
    min_leaf_20 = min(20, max(2, n_s // 10))
    min_w_12 = min(12, max(1, n_s // 12))
    min_w_15 = min(15, max(1, n_s // 10))
    med_y = float(np.median(y_tr))

    if name == "lgbm_main":
        if is_cls:
            return lgb.LGBMClassifier(
                n_estimators=320,
                learning_rate=0.025,
                num_leaves=23,
                min_child_samples=min_leaf_25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=3.0,
                random_state=seed + 10 + j,
                n_jobs=1,
                verbose=-1,
            ).fit(X_tr, y_tr)
        return lgb.LGBMRegressor(
            objective="regression_l1" if is_cost else "regression",
            n_estimators=380,
            learning_rate=0.025,
            num_leaves=25,
            min_child_samples=min_leaf_25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=3.0,
            random_state=seed + 10 + j,
            n_jobs=1,
            verbose=-1,
        ).fit(X_tr, y_tr)
    if name == "lgbm_huber":
        if is_cls:
            return lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.02,
                num_leaves=15,
                min_child_samples=min_leaf_35,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=seed + 20 + j,
                n_jobs=1,
                verbose=-1,
            ).fit(X_tr, y_tr)
        return lgb.LGBMRegressor(
            objective="huber",
            alpha=0.25,
            n_estimators=380,
            learning_rate=0.025,
            num_leaves=25,
            min_child_samples=min_leaf_25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=3.0,
            random_state=seed + 20 + j,
            n_jobs=1,
            verbose=-1,
        ).fit(X_tr, y_tr)
    if name == "lgbm_pure":
        if is_cls:
            return lgb.LGBMClassifier(
                n_estimators=380,
                learning_rate=0.025,
                num_leaves=27,
                min_child_samples=min_leaf_20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=2.0,
                random_state=seed + 25 + j,
                n_jobs=1,
                verbose=-1,
            ).fit(Xp_tr, y_tr)
        return lgb.LGBMRegressor(
            objective="huber" if is_cost else "regression",
            alpha=0.30,
            n_estimators=420,
            learning_rate=0.025,
            num_leaves=27,
            min_child_samples=min_leaf_20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=2.0,
            random_state=seed + 25 + j,
            n_jobs=1,
            verbose=-1,
        ).fit(Xp_tr, y_tr)
    if name == "xgb_main":
        if is_cls:
            return xgb.XGBClassifier(
                objective="binary:logistic",
                n_estimators=280,
                learning_rate=0.025,
                max_depth=4,
                min_child_weight=min_w_12,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=3.0,
                tree_method="hist",
                random_state=seed + 30 + j,
                n_jobs=2,
                verbosity=0,
            ).fit(X_tr, y_tr)
        return xgb.XGBRegressor(
            objective="reg:absoluteerror" if is_cost else "reg:squarederror",
            base_score=med_y,
            n_estimators=320,
            learning_rate=0.025,
            max_depth=4,
            min_child_weight=min_w_12,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=3.0,
            tree_method="hist",
            random_state=seed + 30 + j,
            n_jobs=2,
            verbosity=0,
        ).fit(X_tr, y_tr)
    if name == "xgb_huber":
        if is_cls:
            return xgb.XGBClassifier(
                objective="binary:logistic",
                n_estimators=220,
                learning_rate=0.02,
                max_depth=3,
                min_child_weight=min_w_15,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=0.5,
                reg_lambda=5.0,
                tree_method="hist",
                random_state=seed + 40 + j,
                n_jobs=2,
                verbosity=0,
            ).fit(X_tr, y_tr)
        return xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=0.35,
            base_score=med_y,
            n_estimators=320,
            learning_rate=0.025,
            max_depth=4,
            min_child_weight=min_w_12,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=3.0,
            tree_method="hist",
            random_state=seed + 40 + j,
            n_jobs=2,
            verbosity=0,
        ).fit(X_tr, y_tr)
    if name == "et_rich":
        cls = ExtraTreesClassifier if is_cls else ExtraTreesRegressor
        return cls(
            n_estimators=220,
            min_samples_leaf=min(5, max(1, n_s // 20)),
            max_features=0.65,
            random_state=seed + 50 + j,
            n_jobs=2,
        ).fit(X_tr, y_tr)
    if name == "qdeb_lgbm":
        return lgb.LGBMRegressor(
            objective="huber" if is_cost else "regression",
            n_estimators=320,
            learning_rate=0.025,
            num_leaves=23,
            min_child_samples=min_leaf_25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=3.0,
            random_state=seed + 60 + j,
            n_jobs=1,
            verbose=-1,
        ).fit(X_tr, resid_tr)
    raise ValueError(f"unknown base learner: {name}")


def _pred_tree(mdl, X: np.ndarray, is_cls: bool) -> np.ndarray:
    return mdl.predict_proba(X)[:, 1] if is_cls else mdl.predict(X)


def fit_predict_stackrank_v2(
    dev_ids: list[str],
    union: list[str],
    te: list[str],
    cands: list[str],
    cf: dict[str, np.ndarray],
    recs: dict[str, dict],
    data_rows: list[tuple[str, str, list[float], float]],
    fold: dict[str, int],
    is_bin: bool,
    text_feat_fn: Callable[[dict], np.ndarray],
    probe_feat_fn: Callable[[dict], np.ndarray],
    has_crash: bool = False,
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    from sklearn.decomposition import PCA

    assert len(set(dev_ids) & set(te)) == 0, "TEST leakage into DEV!"
    assert len(set(union) & set(te)) == 0, "TEST leakage into DEV union!"
    t_fit0 = time.perf_counter()

    all_dev_q = sorted(set(dev_ids) | set(union))
    q2i = {t: i for i, t in enumerate(all_dev_q)}
    all_p = sorted(cf.keys())
    p2i = {k: i for i, k in enumerate(all_p)}
    n_plans = len(all_p)

    def _extra_feat(rec: dict) -> np.ndarray:
        tf = rec["text_feat"] if "text_feat" in rec else text_feat_fn(rec)
        pf = rec["probe_feat"] if "probe_feat" in rec else probe_feat_fn(rec)
        return np.concatenate([tf, pf])

    E_tr_all = np.array([recs[t]["emb"] for t in all_dev_q], dtype=np.float64)
    En_tr_all = E_tr_all / np.maximum(
        np.linalg.norm(E_tr_all, axis=1, keepdims=True), 1e-12
    )
    Q_ex_tr_all = np.array(
        [_extra_feat(recs[t]) for t in all_dev_q], dtype=np.float64
    )
    P_mat = np.array([cf[k] for k in all_p], dtype=np.float64)
    Kp_tan = _tanimoto_matrix(P_mat, P_mat)

    T_ids = [r[0] for r in data_rows]
    K_ids = [r[1] for r in data_rows]
    Y = np.array([r[2] for r in data_rows], dtype=np.float64)
    raw_y = np.array([r[3] for r in data_rows], dtype=np.float64)
    is_crash = (raw_y < 0).astype(np.float64)
    tr_qi = np.array([q2i[t] for t in T_ids], dtype=int)
    tr_pi = np.array([p2i[k] for k in K_ids], dtype=int)
    u_qi = np.array([q2i[t] for t in union], dtype=int)
    cand_pi = np.array([p2i[k] for k in cands], dtype=int)
    groups = _build_multi_query_groups(T_ids)

    eff_bin = bool(is_bin and len(np.unique((Y[:, 0] > 0.5).astype(int))) >= 2)
    names_per_j = [
        list(Q_BIN_NAMES if eff_bin else Q_CONT_NAMES),
        list(COST_BASE_NAMES),
        list(COST_BASE_NAMES),
    ]
    oof_j_list = [
        np.zeros((len(Y), len(names_per_j[j])), dtype=np.float64) for j in range(3)
    ]
    u_j_list = [
        np.zeros((len(union), len(cands), len(names_per_j[j])), dtype=np.float64)
        for j in range(3)
    ]

    for f in range(n_folds):
        tr_idx = np.array([i for i, t in enumerate(T_ids) if fold[t] != f], dtype=int)
        va_idx = np.array([i for i, t in enumerate(T_ids) if fold[t] == f], dtype=int)
        u_idx = np.array([i for i, t in enumerate(union) if fold[t] == f], dtype=int)
        if len(tr_idx) == 0:
            continue

        qt, pt = tr_qi[tr_idx], tr_pi[tr_idx]
        qv, pv = tr_qi[va_idx], tr_pi[va_idx]
        qu = u_qi[u_idx]
        T_ids_tr = [T_ids[i] for i in tr_idx]

        u_trq, inv_trq = np.unique(qt, return_inverse=True)
        u_vaq, inv_vaq = (
            np.unique(qv, return_inverse=True)
            if len(va_idx)
            else (np.array([], dtype=int), np.array([], dtype=int))
        )
        kp = _fit_query_kernel_params(En_tr_all[u_trq], Q_ex_tr_all[u_trq])
        med_d = kp["med_d"]
        Z_trq = (Q_ex_tr_all[u_trq] - kp["mu_ex"]) / kp["sd_ex"]
        Z_vaq = (
            (Q_ex_tr_all[u_vaq] - kp["mu_ex"]) / kp["sd_ex"]
            if len(va_idx)
            else np.empty((0, Q_ex_tr_all.shape[1]))
        )
        Z_uq = (
            (Q_ex_tr_all[qu] - kp["mu_ex"]) / kp["sd_ex"]
            if len(u_idx)
            else np.empty((0, Q_ex_tr_all.shape[1]))
        )

        C_tt = np.clip(En_tr_all[u_trq] @ En_tr_all[u_trq].T, -1.0, 1.0)
        C_vt = (
            np.clip(En_tr_all[u_vaq] @ En_tr_all[u_trq].T, -1.0, 1.0)
            if len(va_idx)
            else np.empty((0, len(u_trq)))
        )
        C_ut = (
            np.clip(En_tr_all[qu] @ En_tr_all[u_trq].T, -1.0, 1.0)
            if len(u_idx)
            else np.empty((0, len(u_trq)))
        )

        Kq_rbf_tt = _eval_query_kernel(C_tt, Z_trq, Z_trq, med_d, "rbf", 1.5)
        Kq_rbf_vt = (
            _eval_query_kernel(C_vt, Z_vaq, Z_trq, med_d, "rbf", 1.5)
            if len(va_idx)
            else None
        )
        Kq_rbf_ut = (
            _eval_query_kernel(C_ut, Z_uq, Z_trq, med_d, "rbf", 1.5)
            if len(u_idx)
            else None
        )

        Kq_mat_tt = _eval_query_kernel(C_tt, Z_trq, Z_trq, med_d, "matern12", 1.5)
        Kq_mat_vt = (
            _eval_query_kernel(C_vt, Z_vaq, Z_trq, med_d, "matern12", 1.5)
            if len(va_idx)
            else None
        )
        Kq_mat_ut = (
            _eval_query_kernel(C_ut, Z_uq, Z_trq, med_d, "matern12", 1.5)
            if len(u_idx)
            else None
        )

        Kq_ms_tt = _eval_query_kernel(C_tt, Z_trq, Z_trq, med_d, "multiscale", 1.0)
        Kq_ms_vt = (
            _eval_query_kernel(C_vt, Z_vaq, Z_trq, med_d, "multiscale", 1.0)
            if len(va_idx)
            else None
        )
        Kq_ms_ut = (
            _eval_query_kernel(C_ut, Z_uq, Z_trq, med_d, "multiscale", 1.0)
            if len(u_idx)
            else None
        )

        fold_bin = bool(
            eff_bin and len(np.unique((Y[tr_idx, 0] > 0.5).astype(int))) >= 2
        )
        m_rbf = _ProductKRRModel("rbf", 1.5, 0.25, 1.0, 1.0, 0.6, 0.8, "l2").fit(
            Kq_rbf_tt, inv_trq, pt, Kp_tan, Y[tr_idx]
        )
        m_mat = _ProductKRRModel("matern12", 1.5, 0.25, 1.0, 1.0, 0.6, 0.8, "l2").fit(
            Kq_mat_tt, inv_trq, pt, Kp_tan, Y[tr_idx]
        )
        m_shp = _ProductKRRModel("multiscale", 1.0, 0.35, 1.0, 1.0, 1.2, 0.6, "l2").fit(
            Kq_ms_tt, inv_trq, pt, Kp_tan, Y[tr_idx]
        )
        m_hc = _ProductKRRModel(
            "multiscale", 1.0, 0.25, 1.0, 1.0, 0.6, 0.8, "huber", huber_delta=0.30
        ).fit(Kq_ms_tt, inv_trq, pt, Kp_tan, Y[tr_idx, 1:3])
        m_logq = (
            _ProductKRRModel(
                "multiscale", 1.0, 0.25, 1.0, 1.0, 0.6, 0.8, "logistic"
            ).fit(Kq_ms_tt, inv_trq, pt, Kp_tan, Y[tr_idx, 0:1])
            if eff_bin
            else None
        )

        va_krr = (
            {
                "krr_rbf": m_rbf.predict_rows(Kq_rbf_vt, inv_vaq, pv),
                "krr_mat12": m_mat.predict_rows(Kq_mat_vt, inv_vaq, pv),
                "krr_sharp": m_shp.predict_rows(Kq_ms_vt, inv_vaq, pv),
            }
            if len(va_idx)
            else {}
        )
        u_krr = (
            {
                "krr_rbf": m_rbf.predict_grid(Kq_rbf_ut, cand_pi),
                "krr_mat12": m_mat.predict_grid(Kq_mat_ut, cand_pi),
                "krr_sharp": m_shp.predict_grid(Kq_ms_ut, cand_pi),
            }
            if len(u_idx)
            else {}
        )
        va_hc = m_hc.predict_rows(Kq_ms_vt, inv_vaq, pv) if len(va_idx) else None
        u_hc = m_hc.predict_grid(Kq_ms_ut, cand_pi) if len(u_idx) else None
        va_lq = (
            m_logq.predict_rows(Kq_ms_vt, inv_vaq, pv)[:, 0]
            if (eff_bin and len(va_idx))
            else None
        )
        u_lq = (
            m_logq.predict_grid(Kq_ms_ut, cand_pi)[:, :, 0]
            if (eff_bin and len(u_idx))
            else None
        )

        for j in range(3):
            for bi, bn in enumerate(names_per_j[j]):
                if bn in va_krr:
                    if len(va_idx):
                        oof_j_list[j][va_idx, bi] = va_krr[bn][:, j]
                    if len(u_idx):
                        u_j_list[j][u_idx, :, bi] = u_krr[bn][:, :, j]
                elif bn == "krr_log_huber":
                    if j == 0:
                        if len(va_idx):
                            oof_j_list[0][va_idx, bi] = va_lq
                        if len(u_idx):
                            u_j_list[0][u_idx, :, bi] = u_lq
                    else:
                        if len(va_idx):
                            oof_j_list[j][va_idx, bi] = va_hc[:, j - 1]
                        if len(u_idx):
                            u_j_list[j][u_idx, :, bi] = u_hc[:, :, j - 1]

        n_pca_f = min(PCA_DIMS_V2, len(u_trq), E_tr_all.shape[1])
        pca = PCA(n_pca_f, random_state=seed).fit(E_tr_all[u_trq])
        Qp_tr = pca.transform(E_tr_all[qt])
        Qp_va = pca.transform(E_tr_all[qv]) if len(va_idx) else None
        Qp_u = pca.transform(E_tr_all[qu]) if len(u_idx) else None

        tr_eb, tr_nw, full_pmat, full_nw = _inner_oof_eb_nw(
            En_tr_all,
            qt,
            pt,
            Y[tr_idx],
            is_crash[tr_idx],
            T_ids_tr,
            Kp_tan,
            n_plans,
            med_d,
        )
        va_nw = (
            full_nw.transform_queries(C_vt, target_inv_q=inv_vaq, target_pi=pv)
            if len(va_idx)
            else None
        )
        u_nw_list = (
            full_nw.transform_queries(C_ut, cand_pi=cand_pi) if len(u_idx) else []
        )

        X_tr = np.hstack([P_mat[pt], tr_eb, tr_nw, Qp_tr, Q_ex_tr_all[qt]]).astype(
            np.float32
        )
        X_va = (
            np.hstack([P_mat[pv], full_pmat[pv], va_nw, Qp_va, Q_ex_tr_all[qv]]).astype(
                np.float32
            )
            if len(va_idx)
            else None
        )
        Xp_tr = np.hstack([P_mat[pt], Qp_tr, Q_ex_tr_all[qt]]).astype(np.float32)
        Xp_va = (
            np.hstack([P_mat[pv], Qp_va, Q_ex_tr_all[qv]]).astype(np.float32)
            if len(va_idx)
            else None
        )

        X_u_list, Xp_u_list = [], []
        if len(u_idx):
            for ci, cpi in enumerate(cand_pi):
                cpi_arr = np.full(len(qu), cpi, dtype=int)
                X_u_list.append(
                    np.hstack(
                        [
                            P_mat[cpi_arr],
                            full_pmat[cpi_arr],
                            u_nw_list[ci],
                            Qp_u,
                            Q_ex_tr_all[qu],
                        ]
                    ).astype(np.float32)
                )
                Xp_u_list.append(
                    np.hstack([P_mat[cpi_arr], Qp_u, Q_ex_tr_all[qu]]).astype(
                        np.float32
                    )
                )

        tr_uq_sorted = sorted(set(T_ids_tr))
        n_in3 = min(3, max(1, len(tr_uq_sorted)))
        in_fold3 = {t: idx % n_in3 for idx, t in enumerate(tr_uq_sorted)}
        qb_tr_oof = np.zeros((len(tr_idx), 3), dtype=np.float64)
        if n_in3 >= 2:
            for inf3 in range(n_in3):
                itr = np.array(
                    [loc for loc, t in enumerate(T_ids_tr) if in_fold3[t] != inf3],
                    dtype=int,
                )
                iva = np.array(
                    [loc for loc, t in enumerate(T_ids_tr) if in_fold3[t] == inf3],
                    dtype=int,
                )
                if len(itr) == 0 or len(iva) == 0:
                    continue
                Kq_ii = Kq_rbf_tt[np.ix_(inv_trq[itr], inv_trq[itr])].copy()
                Kq_ii[np.diag_indices_from(Kq_ii)] += 1.0
                mu_i = Y[tr_idx[itr]].mean(axis=0)
                d_i = cho_solve(
                    cho_factor(Kq_ii, lower=True, check_finite=False),
                    Y[tr_idx[itr]] - mu_i,
                    check_finite=False,
                )
                qb_tr_oof[iva] = (
                    Kq_rbf_tt[np.ix_(inv_trq[iva], inv_trq[itr])] @ d_i + mu_i
                )
        else:
            qb_tr_oof[:] = Y[tr_idx].mean(axis=0)

        Kq_qq = Kq_rbf_tt[np.ix_(inv_trq, inv_trq)].copy()
        Kq_qq[np.diag_indices_from(Kq_qq)] += 1.0
        mu_q = Y[tr_idx].mean(axis=0)
        d_q = cho_solve(
            cho_factor(Kq_qq, lower=True, check_finite=False),
            Y[tr_idx] - mu_q,
            check_finite=False,
        )
        d_q_by_u = np.stack(
            [
                np.bincount(inv_trq, weights=d_q[:, jj], minlength=len(u_trq))
                for jj in range(3)
            ],
            axis=1,
        )
        qb_va = (Kq_rbf_vt @ d_q_by_u)[inv_vaq] + mu_q if len(va_idx) else None
        qb_u = (Kq_rbf_ut @ d_q_by_u) + mu_q if len(u_idx) else None

        for j in range(3):
            is_cls = j == 0 and fold_bin
            y_tr_j = (Y[tr_idx, 0] > 0.5).astype(int) if is_cls else Y[tr_idx, j]
            resid_j = Y[tr_idx, j] - qb_tr_oof[:, j]
            for bi, bn in enumerate(names_per_j[j]):
                if bn.startswith("krr_"):
                    continue
                mdl = _fit_tree_learner(
                    bn, j, is_cls, X_tr, Xp_tr, y_tr_j, resid_j, seed
                )
                if bn == "lgbm_pure":
                    if len(va_idx):
                        oof_j_list[j][va_idx, bi] = _pred_tree(mdl, Xp_va, is_cls)
                    if len(u_idx):
                        for ci in range(len(cands)):
                            u_j_list[j][u_idx, ci, bi] = _pred_tree(
                                mdl, Xp_u_list[ci], is_cls
                            )
                elif bn == "qdeb_lgbm":
                    if len(va_idx):
                        oof_j_list[j][va_idx, bi] = qb_va[:, j] + mdl.predict(X_va)
                    if len(u_idx):
                        for ci in range(len(cands)):
                            u_j_list[j][u_idx, ci, bi] = qb_u[:, j] + mdl.predict(
                                X_u_list[ci]
                            )
                else:
                    if len(va_idx):
                        oof_j_list[j][va_idx, bi] = _pred_tree(mdl, X_va, is_cls)
                    if len(u_idx):
                        for ci in range(len(cands)):
                            u_j_list[j][u_idx, ci, bi] = _pred_tree(
                                mdl, X_u_list[ci], is_cls
                            )

    oof_j_list[0] = np.clip(oof_j_list[0], 0.0, 1.0)
    u_j_list[0] = np.clip(u_j_list[0], 0.0, 1.0)

    weights_list, biases_list, duan_smear = [], [], [1.0, 1.0, 1.0]
    H_disp = np.zeros((len(union), len(cands), 3), dtype=np.float64)

    for j in range(3):
        is_cls = j == 0 and eff_bin
        is_cost = j > 0
        y_col = (Y[:, 0] > 0.5).astype(int) if is_cls else Y[:, j]
        y_lo = 0.0 if j == 0 else float(np.percentile(y_col, 0.2)) - 0.15
        y_hi = 1.0 if j == 0 else float(np.percentile(y_col, 99.8)) + 0.15
        wj, bj = _fit_dual_stack_v2(oof_j_list[j], y_col, groups, is_cls, is_cost)
        weights_list.append(wj)
        biases_list.append(bj)
        raw_oof_j = oof_j_list[j] @ wj
        if is_cost:
            duan_smear[j] = float(
                np.mean(np.exp(np.clip(y_col - raw_oof_j, -4.0, 4.0)))
            )
        H_disp[:, :, j] = np.clip(
            np.einsum("ucm,m->uc", u_j_list[j], wj) + bj, y_lo, y_hi
        )

    active_by_j = [
        set(
            names_per_j[j][i]
            for i in range(len(names_per_j[j]))
            if weights_list[j][i] > 1e-4
        )
        for j in range(3)
    ]
    all_active = set().union(*active_by_j)
    need_krr_rbf = ("krr_rbf" in all_active) or ("qdeb_lgbm" in all_active)
    need_krr_mat = "krr_mat12" in all_active
    need_krr_ms = ("krr_sharp" in all_active) or ("krr_log_huber" in all_active)
    need_tree_feats = any(
        n in all_active
        for n in (
            "lgbm_main",
            "lgbm_huber",
            "xgb_main",
            "xgb_huber",
            "et_rich",
            "qdeb_lgbm",
        )
    )
    need_pure_feats = "lgbm_pure" in all_active

    u_full_q, inv_full_q = np.unique(tr_qi, return_inverse=True)
    kp_f = _fit_query_kernel_params(En_tr_all[u_full_q], Q_ex_tr_all[u_full_q])
    med_d_f = kp_f["med_d"]
    Z_full_q = (Q_ex_tr_all[u_full_q] - kp_f["mu_ex"]) / kp_f["sd_ex"]
    C_full_tt = np.clip(En_tr_all[u_full_q] @ En_tr_all[u_full_q].T, -1.0, 1.0)

    Kq_rbf_f = (
        _eval_query_kernel(C_full_tt, Z_full_q, Z_full_q, med_d_f, "rbf", 1.5)
        if need_krr_rbf
        else None
    )
    Kq_mat_f = (
        _eval_query_kernel(C_full_tt, Z_full_q, Z_full_q, med_d_f, "matern12", 1.5)
        if need_krr_mat
        else None
    )
    Kq_ms_f = (
        _eval_query_kernel(C_full_tt, Z_full_q, Z_full_q, med_d_f, "multiscale", 1.0)
        if need_krr_ms
        else None
    )

    krr_models = {}
    if "krr_rbf" in all_active:
        krr_models["krr_rbf"] = _ProductKRRModel(
            "rbf", 1.5, 0.25, 1.0, 1.0, 0.6, 0.8, "l2"
        ).fit(Kq_rbf_f, inv_full_q, tr_pi, Kp_tan, Y)
    if "krr_mat12" in all_active:
        krr_models["krr_mat12"] = _ProductKRRModel(
            "matern12", 1.5, 0.25, 1.0, 1.0, 0.6, 0.8, "l2"
        ).fit(Kq_mat_f, inv_full_q, tr_pi, Kp_tan, Y)
    if "krr_sharp" in all_active:
        krr_models["krr_sharp"] = _ProductKRRModel(
            "multiscale", 1.0, 0.35, 1.0, 1.0, 1.2, 0.6, "l2"
        ).fit(Kq_ms_f, inv_full_q, tr_pi, Kp_tan, Y)
    if "krr_log_huber" in active_by_j[0] and eff_bin:
        krr_models["krr_log_q"] = _ProductKRRModel(
            "multiscale", 1.0, 0.25, 1.0, 1.0, 0.6, 0.8, "logistic"
        ).fit(Kq_ms_f, inv_full_q, tr_pi, Kp_tan, Y[:, 0:1])
    if ("krr_log_huber" in active_by_j[1]) or ("krr_log_huber" in active_by_j[2]):
        krr_models["krr_huber_c"] = _ProductKRRModel(
            "multiscale", 1.0, 0.25, 1.0, 1.0, 0.6, 0.8, "huber", huber_delta=0.30
        ).fit(Kq_ms_f, inv_full_q, tr_pi, Kp_tan, Y[:, 1:3])

    n_pca_full = min(PCA_DIMS_V2, len(u_full_q), E_tr_all.shape[1])
    pca_f = (
        PCA(n_pca_full, random_state=seed).fit(E_tr_all[u_full_q])
        if (need_tree_feats or need_pure_feats)
        else None
    )
    full_pmat_f, full_nw_f, X_tr_f, Xp_tr_f = None, None, None, None
    if need_tree_feats:
        Qp_tr_f = pca_f.transform(E_tr_all[tr_qi])
        tr_eb_f, tr_nw_f, full_pmat_f, full_nw_f = _inner_oof_eb_nw(
            En_tr_all, tr_qi, tr_pi, Y, is_crash, T_ids, Kp_tan, n_plans, med_d_f
        )
        X_tr_f = np.hstack(
            [P_mat[tr_pi], tr_eb_f, tr_nw_f, Qp_tr_f, Q_ex_tr_all[tr_qi]]
        ).astype(np.float32)
    if need_pure_feats:
        Qp_tr_f = pca_f.transform(E_tr_all[tr_qi])
        Xp_tr_f = np.hstack([P_mat[tr_pi], Qp_tr_f, Q_ex_tr_all[tr_qi]]).astype(
            np.float32
        )

    qb_resid_full, d_q_by_u_f, mu_q_f = None, None, None
    if "qdeb_lgbm" in all_active:
        qb_oof_f = np.zeros((len(Y), 3), dtype=np.float64)
        for ff in range(n_folds):
            itr = np.array([i for i, t in enumerate(T_ids) if fold[t] != ff], dtype=int)
            iva = np.array([i for i, t in enumerate(T_ids) if fold[t] == ff], dtype=int)
            if len(itr) == 0 or len(iva) == 0:
                continue
            Kq_ii = Kq_rbf_f[np.ix_(inv_full_q[itr], inv_full_q[itr])].copy()
            Kq_ii[np.diag_indices_from(Kq_ii)] += 1.0
            mu_i = Y[itr].mean(axis=0)
            d_i = cho_solve(
                cho_factor(Kq_ii, lower=True, check_finite=False),
                Y[itr] - mu_i,
                check_finite=False,
            )
            qb_oof_f[iva] = (
                Kq_rbf_f[np.ix_(inv_full_q[iva], inv_full_q[itr])] @ d_i + mu_i
            )
        qb_resid_full = Y - qb_oof_f
        Kq_qq = Kq_rbf_f[np.ix_(inv_full_q, inv_full_q)].copy()
        Kq_qq[np.diag_indices_from(Kq_qq)] += 1.0
        mu_q_f = Y.mean(axis=0)
        d_q_f = cho_solve(
            cho_factor(Kq_qq, lower=True, check_finite=False),
            Y - mu_q_f,
            check_finite=False,
        )
        d_q_by_u_f = np.stack(
            [
                np.bincount(inv_full_q, weights=d_q_f[:, jj], minlength=len(u_full_q))
                for jj in range(3)
            ],
            axis=1,
        )

    tree_models = [{} for _ in range(3)]
    for j in range(3):
        is_cls = j == 0 and eff_bin
        y_col = (Y[:, 0] > 0.5).astype(int) if is_cls else Y[:, j]
        for bn in active_by_j[j]:
            if not bn.startswith("krr_"):
                tree_models[j][bn] = _fit_tree_learner(
                    bn,
                    j,
                    is_cls,
                    X_tr_f,
                    Xp_tr_f,
                    y_col,
                    qb_resid_full[:, j] if qb_resid_full is not None else None,
                    seed,
                )

    fit_s = time.perf_counter() - t_fit0

    E_te_raw = np.array([recs[t]["emb"] for t in te], dtype=np.float64)
    Q_ex_te_raw = np.array([_extra_feat(recs[t]) for t in te], dtype=np.float64)
    En_trq_ref = En_tr_all[u_full_q]

    t_inf0 = time.perf_counter()
    En_te = E_te_raw / np.maximum(
        np.linalg.norm(E_te_raw, axis=1, keepdims=True), 1e-12
    )
    Z_te = (Q_ex_te_raw - kp_f["mu_ex"]) / kp_f["sd_ex"]
    C_te_tr = np.clip(En_te @ En_trq_ref.T, -1.0, 1.0)

    Kq_rbf_te = (
        _eval_query_kernel(C_te_tr, Z_te, Z_full_q, med_d_f, "rbf", 1.5)
        if need_krr_rbf
        else None
    )
    Kq_mat_te = (
        _eval_query_kernel(C_te_tr, Z_te, Z_full_q, med_d_f, "matern12", 1.5)
        if need_krr_mat
        else None
    )
    Kq_ms_te = (
        _eval_query_kernel(C_te_tr, Z_te, Z_full_q, med_d_f, "multiscale", 1.0)
        if need_krr_ms
        else None
    )

    te_krr = {}
    if "krr_rbf" in krr_models:
        te_krr["krr_rbf"] = krr_models["krr_rbf"].predict_grid(Kq_rbf_te, cand_pi)
    if "krr_mat12" in krr_models:
        te_krr["krr_mat12"] = krr_models["krr_mat12"].predict_grid(Kq_mat_te, cand_pi)
    if "krr_sharp" in krr_models:
        te_krr["krr_sharp"] = krr_models["krr_sharp"].predict_grid(Kq_ms_te, cand_pi)
    te_log_q = (
        krr_models["krr_log_q"].predict_grid(Kq_ms_te, cand_pi)[:, :, 0]
        if "krr_log_q" in krr_models
        else None
    )
    te_hub_c = (
        krr_models["krr_huber_c"].predict_grid(Kq_ms_te, cand_pi)
        if "krr_huber_c" in krr_models
        else None
    )

    X_te_list, Xp_te_list = None, None
    if need_tree_feats or need_pure_feats:
        Qp_te = pca_f.transform(E_te_raw)
    if need_tree_feats:
        te_nw_list = full_nw_f.transform_queries(C_te_tr, cand_pi=cand_pi)
        X_te_list = [
            np.hstack(
                [
                    np.repeat(P_mat[cpi][None, :], len(te), axis=0),
                    np.repeat(full_pmat_f[cpi][None, :], len(te), axis=0),
                    te_nw_list[ci],
                    Qp_te,
                    Q_ex_te_raw,
                ]
            ).astype(np.float32)
            for ci, cpi in enumerate(cand_pi)
        ]
    if need_pure_feats:
        Xp_te_list = [
            np.hstack(
                [np.repeat(P_mat[cpi][None, :], len(te), axis=0), Qp_te, Q_ex_te_raw]
            ).astype(np.float32)
            for cpi in cand_pi
        ]
    qb_te = (Kq_rbf_te @ d_q_by_u_f) + mu_q_f if ("qdeb_lgbm" in all_active) else None

    P_disp = np.zeros((len(te), len(cands), 3), dtype=np.float64)
    for j in range(3):
        is_cls = j == 0 and eff_bin
        y_col = (Y[:, 0] > 0.5).astype(int) if is_cls else Y[:, j]
        y_lo = 0.0 if j == 0 else float(np.percentile(y_col, 0.2)) - 0.15
        y_hi = 1.0 if j == 0 else float(np.percentile(y_col, 99.8)) + 0.15
        acc_j = np.zeros((len(te), len(cands)), dtype=np.float64)
        for i, bn in enumerate(names_per_j[j]):
            w = weights_list[j][i]
            if w <= 1e-4:
                continue
            if bn in te_krr:
                p_bn = te_krr[bn][:, :, j]
            elif bn == "krr_log_huber":
                p_bn = te_log_q if j == 0 else te_hub_c[:, :, j - 1]
            elif bn == "lgbm_pure":
                p_bn = np.stack(
                    [
                        _pred_tree(tree_models[j][bn], Xp_te_list[ci], is_cls)
                        for ci in range(len(cands))
                    ],
                    axis=1,
                )
            elif bn == "qdeb_lgbm":
                p_bn = np.stack(
                    [
                        qb_te[:, j] + tree_models[j][bn].predict(X_te_list[ci])
                        for ci in range(len(cands))
                    ],
                    axis=1,
                )
            else:
                p_bn = np.stack(
                    [
                        _pred_tree(tree_models[j][bn], X_te_list[ci], is_cls)
                        for ci in range(len(cands))
                    ],
                    axis=1,
                )
            if j == 0:
                p_bn = np.clip(p_bn, 0.0, 1.0)
            acc_j += w * p_bn
        P_disp[:, :, j] = np.clip(acc_j + biases_list[j], y_lo, y_hi)

    H_route = H_disp.copy()
    P_route = P_disp.copy()
    kap_q = 1.0
    if len(cands) > 1:
        H0 = H_disp[:, :, 0]
        H_qm = H0.mean(axis=1, keepdims=True)
        pm_u = (H0 - H_qm).mean(axis=0, keepdims=True)
        H_in = (H0 - H_qm) - pm_u
        sig_e = float(np.std(H_in))
        if sig_e > 1e-9:
            sig_m = np.array(
                [
                    float(
                        np.std(
                            (
                                u_j_list[0][:, :, m]
                                - u_j_list[0][:, :, m].mean(1, keepdims=True)
                            )
                            - (
                                u_j_list[0][:, :, m]
                                - u_j_list[0][:, :, m].mean(1, keepdims=True)
                            ).mean(0, keepdims=True)
                        )
                    )
                    for m in range(len(names_per_j[0]))
                ]
            )
            kap_q = max(
                1.0, min(KAPPA_ANOVA_CAP, float(np.dot(weights_list[0], sig_m) / sig_e))
            )
        P0 = P_disp[:, :, 0]
        P_qm = P0.mean(axis=1, keepdims=True)
        P_in = (P0 - P_qm) - pm_u
        H_route[:, :, 0] = H_qm + pm_u + kap_q * H_in
        P_route[:, :, 0] = P_qm + pm_u + kap_q * P_in

    inf_ms_per_query = (time.perf_counter() - t_inf0) * 1000.0 / max(len(te), 1)

    meta = {
        "version": "stackrank-v2",
        "gamma_within": GAMMA_WITHIN_V2,
        "min_stack_weight": MIN_STACK_WEIGHT,
        "weights": {
            METRIC_NAMES[j]: {
                names_per_j[j][i]: round(float(weights_list[j][i]), 4)
                for i in range(len(names_per_j[j]))
                if weights_list[j][i] > 1e-4
            }
            for j in range(3)
        },
        "log_bias": {
            METRIC_NAMES[j]: round(float(biases_list[j]), 4) for j in range(3)
        },
        "duan_smear": {
            METRIC_NAMES[j]: round(float(duan_smear[j]), 4) for j in range(3)
        },
        "kappa_anova_quality": round(kap_q, 4),
        "inf_ms_per_query": round(inf_ms_per_query, 2),
        "fit_seconds": round(fit_s, 1),
    }
    return H_route, P_route, P_disp, meta
