from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

NUM_CHAINS, N_STEPS = 6, 16
ETA, KAPPA = 0.25, 0.1


@dataclass
class PCNResult:
    samples: list
    steps: int
    accepted: int
    proposals: int


def ehvi_log_lik(score, temperature: float = KAPPA):
    def f(configs) -> torch.Tensor:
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
    eta: float = ETA,
) -> PCNResult:
    """Run n_steps preconditioned Crank-Nicolson (pCN) MCMC proposals per chain
    at fixed step size eta=0.25 and temperature kappa=0.1 (Paper Section 5.3.3 & Alg. 1).
    """
    gen = torch.Generator().manual_seed(seed)
    d = start_z.shape[1]
    z_cur = start_z[torch.arange(chains) % start_z.shape[0]].clone().to(torch.double)
    etas = torch.full((chains, 1), float(eta), dtype=torch.double)

    def log_lik(Z):
        configs = decode_z(Z)
        return log_lik_configs(configs), configs

    ll_cur, _ = log_lik(z_cur)
    samples, seen = [], set()
    accepted = 0
    for _ in range(n_steps):
        nu = torch.randn((chains, d), generator=gen, dtype=torch.double)
        z_cand = torch.sqrt(1.0 - etas**2) * z_cur + etas * nu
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
    return PCNResult(
        samples,
        n_steps,
        accepted,
        n_steps * chains,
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


def select_starting_points(
    gs_configs: Sequence[dict],
    gs_scores: Sequence[float],
    llm_configs: Sequence[dict],
    llm_scores: Sequence[float],
    observations: Sequence,
    objective,
    codec_u,
    key_of,
    *,
    n_starts: int = NUM_CHAINS,
    max_gs: int = 2,
    max_llm: int = 2,
):
    """Build pCN starting-point set A_t per Paper Section 5.3.3 & Algorithm 1:
    up to 2 from S_t^GS by descending alpha_t, up to 2 from S_t^LLM by descending alpha_t,
    and remaining slots from the Pareto frontier F by descending mean quality.
    """
    front, _, front_configs = front_and_starts(observations, objective, codec_u)
    chosen: list[dict] = []
    seen: set[str] = set()

    def _add_top(cfgs: Sequence[dict], scores: Sequence[float], limit: int) -> None:
        if not cfgs or limit <= 0:
            return
        order = sorted(range(len(cfgs)), key=lambda i: -float(scores[i]))
        added = 0
        for idx in order:
            c = cfgs[idx]
            k = key_of(c)
            if k not in seen:
                seen.add(k)
                chosen.append(c)
                added += 1
                if added >= limit or len(chosen) >= n_starts:
                    break

    _add_top(gs_configs, gs_scores, min(max_gs, n_starts))
    if len(chosen) < n_starts:
        _add_top(llm_configs, llm_scores, min(max_llm, n_starts - len(chosen)))
    for c in front_configs:
        if len(chosen) >= n_starts:
            break
        k = key_of(c)
        if k not in seen:
            seen.add(k)
            chosen.append(c)
    if not chosen:
        chosen = list(front_configs[:1]) or [observations[0].config]
    start_z = codec_u(chosen)
    return front, start_z, chosen
