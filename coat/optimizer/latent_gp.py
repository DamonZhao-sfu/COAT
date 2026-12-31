from __future__ import annotations

from collections.abc import Sequence

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import SumMarginalLogLikelihood

from coat.optimizer.acquisition import ObjectiveSpec, Observation
from coat.optimizer.space import CodecV2


def fit_latent_gp(
    codec: CodecV2,
    observations: Sequence[Observation],
    objective: ObjectiveSpec,
    *,
    seed: int = 0,
    maxiter: int = 150,
):
    x = codec.encode_many([o.config for o in observations])
    y, noise = objective.tensors(observations)
    d = x.shape[-1]
    models = [
        SingleTaskGP(
            x,
            y[:, i : i + 1],
            train_Yvar=noise[:, i : i + 1],
            covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d)),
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
