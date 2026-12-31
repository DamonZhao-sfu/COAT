from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel

from coat.grammar import lang as L

KERNEL_ID = "structure-tanimoto"
IMPL_NAMES = tuple(i.name for i in L.IMPLS)
STAGE_ORDER_OPS = ("FILTER_REL", "FILTER_LLM", "RERANK", "MAP", "GRAPH", "JOIN")
ORDER_PAIRS = tuple(
    (a, b) for a in STAGE_ORDER_OPS for b in STAGE_ORDER_OPS if a != b
)
ORDER_FEATURE_NAMES = tuple(f"order:{a}_before_{b}" for a, b in ORDER_PAIRS)
NUMERIC = (
    "branches",
    "operators",
    "llm_ops",
    "has_vec_n",
    "seed_count",
    "has_vthr",
    "vthr",
    "col_task",
    "col_step",
    "has_graph",
    "graph_depth",
    "graph_fanout",
    "has_graph_width",
    "graph_width",
    "dir_forward",
    "dir_backward",
    "dir_both",
    "outcome_success",
    "outcome_failure",
    "has_maxsteps",
    "maxsteps",
    "has_tau",
    "tau",
    "has_llm_cover",
    "llm_cover",
    "view_task",
    "view_summary",
    "view_actions",
    "view_action_obs",
    "view_full",
    "has_window",
    "map_window",
    "has_inject_k",
    "inject_k",
    "has_inject_budget",
    "inject_budget",
)
FEATURE_NAMES = (
    tuple(f"impl:{n}" for n in IMPL_NAMES) + ORDER_FEATURE_NAMES + NUMERIC
)
FEATURE_DIM = len(FEATURE_NAMES)


def _stage_order_indicators(plan: L.Plan) -> list[float]:
    # Assign each non-Q, non-INJECT group to its DAG segment:
    # 0 = first branch, 1 = second branch (if any), 2 = merged stem (at/after binary JOIN).
    segments: list[int] = []
    ops: list[str] = []
    q_seen = 0
    merged = False
    for g in plan:
        if g.op == "Q":
            q_seen += 1
            continue
        if g.op == "INJECT":
            continue
        if g.op == "JOIN" and g.impl and L.IMPL[g.impl].arity == 2:
            merged = True
        seg = 2 if merged else (0 if q_seen <= 1 else 1)
        segments.append(seg)
        if g.op == "FILTER":
            stage_tag = "FILTER_LLM" if g.impl == "filter:llm" else "FILTER_REL"
        else:
            stage_tag = g.op
        ops.append(stage_tag)

    present_pairs: set[tuple[str, str]] = set()
    n = len(ops)
    for i in range(n):
        oi = ops[i]
        if oi not in STAGE_ORDER_OPS:
            continue
        si = segments[i]
        for j in range(i + 1, n):
            oj = ops[j]
            if oj == oi or oj not in STAGE_ORDER_OPS:
                continue
            sj = segments[j]
            if si == sj or (si in (0, 1) and sj == 2):
                present_pairs.add((oi, oj))
    return [1.0 if pair in present_pairs else 0.0 for pair in ORDER_PAIRS]


def plan_features(plan: L.Plan) -> list[float]:
    groups = [g for g in plan if g.op != "Q"]
    impls = [g.impl for g in groups]
    params = [dict(g.params) for g in groups]
    llm = [p for g, p in zip(groups, params) if L.IMPL[g.impl].llm]
    vec = [p for g, p in zip(groups, params) if g.op == "VECTOR"]
    graph = [p for g, p in zip(groups, params) if g.op == "GRAPH"]
    outcome = [
        p.get("outcome") for g, p in zip(groups, params) if g.impl == "filter:outcome"
    ]
    maxsteps_vals = [
        int(p["maxsteps"])
        for g, p in zip(groups, params)
        if g.impl == "filter:max_steps" and "maxsteps" in p
    ]
    tau_vals = [
        float(p["tau"])
        for g, p in zip(groups, params)
        if g.impl == "filter:llm" and "tau" in p
    ]
    cover_vals = [int(p["cover"]) for p in llm if "cover" in p]
    views = {str(p["view"]) for p in llm if "view" in p}
    width_vals = [int(p["width"]) for p in graph if "width" in p]
    dirs = {str(p["dir"]) for p in graph if "dir" in p}
    window_vals = [
        int(p["window"])
        for g, p in zip(groups, params)
        if g.impl == "map:step_window" and "window" in p
    ]
    inject = params[-1] if groups and groups[-1].op == "INJECT" else {}

    def _impl_cap(name: str) -> float:
        if name == "join:fk":
            return 4.0
        if name.startswith(("graph:", "rerank:", "filter:")):
            return 3.0
        return float(L.MAX_Q)

    impl_scaled = [
        min(impls.count(n), _impl_cap(n)) / _impl_cap(n) for n in IMPL_NAMES
    ]
    order_feats = _stage_order_indicators(plan)
    n_branches = sum(1 for g in plan if g.op == "Q")
    n_ops = max(len(groups) - 1, 0)
    sum_vec_n = sum(int(p.get("n", 0)) for p in vec)
    max_vthr = max([float(p.get("vthr", 0.0)) for p in vec] or [0.0])
    llm_cover_norm = min(
        sum(math.log2(1 + c) for c in cover_vals)
        / (L.MAX_LLM * math.log2(1 + 256)),
        1.0,
    )
    numeric = [
        min(n_branches / float(L.MAX_Q), 1.0),
        min(n_ops / float(L.MAX_OPS), 1.0),
        min(len(llm) / float(L.MAX_LLM), 1.0),
        float(bool(vec)),
        min(math.log2(1 + sum_vec_n) / math.log2(1 + 256), 1.0),
        float(max_vthr > 0.0),
        min(max_vthr, 1.0),
        float(any(p.get("col") == "task" for p in vec)),
        float(any(p.get("col") == "step" for p in vec)),
        float(bool(graph)),
        min(max([int(p.get("depth", 0)) for p in graph] or [0]) / 6.0, 1.0),
        min(max([int(p.get("fanout", 0)) for p in graph] or [0]) / 6.0, 1.0),
        float(bool(width_vals)),
        min(max(width_vals or [0]) / 8.0, 1.0),
        float("forward" in dirs),
        float("backward" in dirs),
        float("both" in dirs),
        float("success" in outcome),
        float("failure" in outcome),
        float(bool(maxsteps_vals)),
        min(max(maxsteps_vals or [0]) / 40.0, 1.0),
        float(bool(tau_vals)),
        min(max(tau_vals or [0.0]), 1.0),
        float(bool(cover_vals)),
        llm_cover_norm,
        float("task" in views),
        float("summary" in views),
        float("actions" in views),
        float("action_obs" in views),
        float("full" in views),
        float(bool(window_vals)),
        min(max(window_vals or [0]) / 8.0, 1.0),
        float("k" in inject),
        min(float(inject.get("k", 0)) / 10.0, 1.0),
        float("budget" in inject),
        min(
            math.log2(1 + float(inject.get("budget", 0))) / math.log2(1 + 32768),
            1.0,
        ),
    ]
    out = impl_scaled + order_feats + numeric
    if len(out) != FEATURE_DIM or any(
        v < 0.0 or v > 1.0 + 1e-12 or not math.isfinite(v) for v in out
    ):
        raise ValueError("structure features must be finite and within [0, 1]")
    return out


class FeatureCodec:
    def __init__(self, space, plan_of):
        self.space, self._plan_of = space, plan_of
        self.d = FEATURE_DIM
        self.identity = f"{KERNEL_ID}:{space.identity}:{FEATURE_DIM}"

    def key(self, config) -> str:
        return self.space.key(config)

    def encode(self, config) -> list[float]:
        return plan_features(self._plan_of(config))


class MinMaxKernel(Kernel):
    has_lengthscale = False

    def forward(self, x1, x2, diag=False, **params):
        mn = torch.minimum(x1.unsqueeze(-2), x2.unsqueeze(-3)).sum(-1)
        mx = torch.maximum(x1.unsqueeze(-2), x2.unsqueeze(-3)).sum(-1).clamp_min(1e-12)
        k = mn / mx
        return k.diagonal(dim1=-2, dim2=-1) if diag else k


def fit_structure_gp(
    fcodec: FeatureCodec,
    observations: Sequence,
    objective,
    *,
    seed: int,
    maxiter: int = 200,
):
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    x = torch.tensor(
        [fcodec.encode(o.config) for o in observations], dtype=torch.double
    )
    y, noise = objective.tensors(observations)
    models = [
        SingleTaskGP(
            x,
            y[:, i : i + 1],
            train_Yvar=noise[:, i : i + 1],
            covar_module=ScaleKernel(MinMaxKernel()),
            outcome_transform=Standardize(m=1),
        )
        for i in range(3)
    ]
    model = ModelListGP(*models)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fit_gpytorch_mll(
            SumMarginalLogLikelihood(model.likelihood, model),
            optimizer_kwargs={"options": {"maxiter": maxiter}},
        )
    model.eval()
    return model


def fit_discrete_matern_gp(
    fcodec: FeatureCodec,
    observations: Sequence,
    objective,
    *,
    seed: int,
    maxiter: int = 100,
):
    """Standard noise-aware BoTorch Matern-5/2 GP over discrete plan vectors
    for Table 4 baselines (Discrete GP+qLogNParEGO and RAG-PE).
    """
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    x = torch.tensor(
        [fcodec.encode(o.config) for o in observations], dtype=torch.double
    )
    y, noise = objective.tensors(observations)
    models = [
        SingleTaskGP(
            x,
            y[:, i : i + 1],
            train_Yvar=noise[:, i : i + 1],
            covar_module=ScaleKernel(MaternKernel(nu=2.5)),
            outcome_transform=Standardize(m=1),
        )
        for i in range(3)
    ]
    model = ModelListGP(*models)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fit_gpytorch_mll(
            SumMarginalLogLikelihood(model.likelihood, model),
            optimizer_kwargs={"options": {"maxiter": maxiter}},
        )
    model.eval()
    return model
