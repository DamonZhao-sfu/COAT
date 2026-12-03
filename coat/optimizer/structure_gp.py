from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from gpytorch.kernels import Kernel, ScaleKernel

from coat.grammar import lang as L

KERNEL_ID = "structure-tanimoto"
IMPL_NAMES = tuple(i.name for i in L.IMPLS)
NUMERIC = (
    "branches",
    "operators",
    "llm_ops",
    "llm_cover",
    "seed_count",
    "graph_depth",
    "graph_fanout",
    "inject_k",
    "inject_budget",
    "outcome_success",
    "outcome_failure",
    "col_step",
    "col_task",
    "vthr",
)
FEATURE_NAMES = tuple(f"impl:{n}" for n in IMPL_NAMES) + NUMERIC
FEATURE_DIM = len(FEATURE_NAMES)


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
    inject = params[-1] if groups and groups[-1].op == "INJECT" else {}
    numeric = [
        float(sum(1 for g in plan if g.op == "Q")),
        float(len(groups) - 1),
        float(len(llm)),
        sum(math.log2(1 + p.get("cover", 0)) for p in llm) / 8,
        math.log2(1 + sum(p.get("n", 0) for p in vec)) / 8,
        max([p.get("depth", 0) for p in graph] or [0]) / 6,
        max([p.get("fanout", 0) for p in graph] or [0]) / 6,
        inject.get("k", 0) / 10,
        math.log2(1 + inject.get("budget", 0)) / 15,
        float("success" in outcome),
        float("failure" in outcome),
        float(any(p.get("col") == "step" for p in vec)),
        float(any(p.get("col") == "task" for p in vec)),
        max([float(p.get("vthr", 0.0)) for p in vec] or [0.0]),
    ]
    out = [float(impls.count(n)) for n in IMPL_NAMES] + numeric
    if len(out) != FEATURE_DIM or any(v < 0 or not math.isfinite(v) for v in out):
        raise ValueError("structure features must be finite and non-negative")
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


def gp_summary(model) -> list[dict]:
    return [
        {
            "objective": n,
            "kernel": KERNEL_ID,
            "outputscale": float(m.covar_module.outputscale.detach()),
        }
        for n, m in zip(("Q", "-lnT", "-lnL"), model.models)
    ]


def feature_dict(plan: L.Plan) -> Mapping[str, float]:
    return dict(zip(FEATURE_NAMES, plan_features(plan)))
