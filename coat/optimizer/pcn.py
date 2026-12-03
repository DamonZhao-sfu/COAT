from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

NUM_CHAINS, N_STEPS, BATCH_SIZE = 10, 100, 1
BETA0, TARGET_ACCEPT, BETA_MIN, BETA_MAX = 0.1, 0.234, 1e-6, 1.0
RELAX = 0.05


EHVI_TEMPERATURE = 0.05
MAX_BLOCKS = 10


@dataclass
class PCNResult:
    samples: list
    steps: int
    accepted: int
    proposals: int
    relaxations: int
    final_betas: list
    start_keys: list


def log_prob_improvement(
    mean: torch.Tensor, var: torch.Tensor, front: torch.Tensor
) -> torch.Tensor:
    from botorch.utils.multi_objective.box_decompositions.dominated import (
        DominatedPartitioning,
    )

    ref = front.min(dim=0).values - 1e3
    if front.shape[-1] == 1:
        lo, hi = ref[None], front.max(dim=0).values[None]
    else:
        cells = DominatedPartitioning(ref_point=ref, Y=front).get_hypercell_bounds()
        lo, hi = cells[0], cells[1]
    sd = var.clamp_min(1e-18).sqrt()
    normal = torch.distributions.Normal(
        torch.zeros((), dtype=mean.dtype), torch.ones((), dtype=mean.dtype)
    )
    a = normal.cdf((lo[None] - mean[:, None]) / sd[:, None])
    b = normal.cdf((hi[None] - mean[:, None]) / sd[:, None])
    p_dom = (b - a).clamp_min(0.0).prod(-1).sum(-1).clamp(0.0, 1.0)
    return torch.log1p(-p_dom).clamp_min(-1e8)


def pi_log_lik(features_posterior, front: torch.Tensor):
    def f(configs, relaxations: int) -> torch.Tensor:
        mean, var = features_posterior(configs)
        return log_prob_improvement(mean, var, front - RELAX * relaxations)

    return f


def ehvi_log_lik(score, temperature: float = EHVI_TEMPERATURE):
    def f(configs, relaxations: int) -> torch.Tensor:
        return (
            torch.tensor([float(v) for v in score(configs)], dtype=torch.double)
            / temperature
        ).clamp_min(-1e8)

    return f


def pcn_sample(
    decode_z,
    log_lik_configs,
    key_of,
    start_z: torch.Tensor,
    measured_keys: set,
    *,
    seed: int,
    chains: int = NUM_CHAINS,
    n_steps: int = N_STEPS,
    batch_size: int = BATCH_SIZE,
    relax: bool = False,
) -> PCNResult:
    gen = torch.Generator().manual_seed(seed)
    d = start_z.shape[1]
    z_cur = start_z[torch.arange(chains) % start_z.shape[0]].clone().to(torch.double)
    betas = torch.full((chains, 1), BETA0, dtype=torch.double)
    n_relax = 0

    def log_lik(Z):
        configs = decode_z(Z)
        return log_lik_configs(configs, n_relax), configs

    ll_cur, _ = log_lik(z_cur)
    samples, seen = [], set()
    counter = accepted = 0
    while True:
        if counter > 0 and counter % n_steps == 0:
            if counter >= MAX_BLOCKS * n_steps:
                break
            if relax:
                n_relax += 1
                ll_cur, _ = log_lik(z_cur)
        nu = torch.randn((chains, d), generator=gen, dtype=torch.double)
        z_cand = torch.sqrt(1 - betas**2) * z_cur + betas * nu
        ll_cand, configs = log_lik(z_cand)
        log_alpha = (ll_cand - ll_cur).clamp(-1e8, 0.0)
        accept = log_alpha > torch.log(
            torch.rand(chains, generator=gen, dtype=torch.double)
        )
        for i in torch.where(accept)[0].tolist():
            z_cur[i], ll_cur[i] = z_cand[i], ll_cand[i]
            accepted += 1
            k = key_of(configs[i])
            if k not in measured_keys and k not in seen:
                seen.add(k)
                samples.append((configs[i], k, tuple(z_cand[i].tolist())))
        log_betas = (
            torch.log(betas)
            + 0.5
            * (counter + 1) ** -0.6
            * (torch.exp(log_alpha) - TARGET_ACCEPT)[:, None]
        )
        betas = torch.exp(log_betas).clamp(BETA_MIN, BETA_MAX)
        counter += 1
        if counter >= n_steps and len(samples) >= batch_size:
            break
    return PCNResult(
        samples,
        counter,
        accepted,
        counter * chains,
        n_relax,
        betas.reshape(-1).tolist(),
        [],
    )


def front_and_starts(observations: Sequence, objective, codec_u):
    from botorch.utils.multi_objective.pareto import is_non_dominated

    y, _ = objective.tensors(observations)
    mask = is_non_dominated(y)
    front = y[mask]
    configs = [o.config for o, m in zip(observations, mask.tolist()) if m]

    order = sorted(range(len(configs)), key=lambda i: -float(front[i, 0]))
    U = codec_u([configs[i] for i in order])
    return front, U, [configs[i] for i in order]


def finite(x: float) -> bool:
    return math.isfinite(x)
