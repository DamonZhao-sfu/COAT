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


def propose_latent_lbfgsb(
    model,
    codec: CodecV2,
    x_baseline: torch.Tensor,
    measured_keys: set[str],
    *,
    num_restarts: int = 4,
    raw_samples: int = 32,
    seed: int = 0,
) -> list[dict]:
    from botorch.acquisition.multi_objective.logei import (
        qLogNoisyExpectedHypervolumeImprovement,
    )
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler

    d = codec.d
    bounds = torch.stack(
        [torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)]
    )
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([16]), seed=seed)
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=[-0.1, -0.1, -0.1],
        X_baseline=x_baseline,
        sampler=sampler,
        prune_baseline=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        candidates, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            return_best_only=False,
        )
    u_pts = candidates.detach().reshape(-1, d)
    decoded = codec.decode(u_pts)
    out, seen = [], set()
    for cfg in decoded:
        k = codec.key(cfg)
        if k not in measured_keys and k not in seen:
            seen.add(k)
            out.append(cfg)
    return out
