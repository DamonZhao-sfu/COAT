from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats.qmc import Sobol

from coat.grammar import lang as L
from coat.optimizer import pcn as PCN
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    ObjectiveSpec,
    Observation,
    normalized_hv,
    score_qlognehvi,
)
from coat.optimizer.latent_gp import fit_latent_gp, propose_latent_lbfgsb
from coat.optimizer.llm_proposer import propose_with_llm
from coat.optimizer.pruning import MaterializationCache, should_early_prune
from coat.optimizer.structure_gp import FeatureCodec, fit_structure_gp


@dataclass
class ExplorationConfig:
    dataset: str = "scienceworld"
    budget: int = 50
    n_sobol_init: int = 5
    n_seed_init: int = 3
    n_llm_init: int = 2
    n_global_pool: int = 64
    pcn_chains: int = 10
    pcn_steps: int = 20
    pcn_batch: int = 4
    mc_samples: int = 32
    use_structure_gp: bool = True
    use_materialization_reuse: bool = True
    use_early_pruning: bool = True
    use_llm_proposer: bool = True
    use_local_refinement: bool = True
    search_mode: str = "joint"
    offline_llm_fallback: bool = True
    proposer_url: str = ""
    proposer_api_key: str = ""
    proposer_model: str = "gpt-5.6-luna"
    seed: int = 0
    mini_batch_frac: float = 0.05
    warm_start_configs: list[dict] = field(default_factory=list)


def _sobol_latent_candidates(
    codec: PC.CodecV2, n: int, avoid: set[str], seed: int
) -> list[dict]:
    d = codec.d
    sampler = Sobol(d=d, scramble=True, seed=seed)
    m = max(4, math.ceil(math.log2(max(n * 4, 16))))
    u = sampler.random_base2(m=min(m, 10))
    u = np.clip(u, 1e-4, 1.0 - 1e-4)
    from scipy.stats import norm

    z = torch.tensor(norm.ppf(u), dtype=torch.double)
    decoded = codec.decode_z(z)
    out, seen = [], set()
    for cfg in decoded:
        k = PC.key_v2(cfg)
        if k not in avoid and k not in seen:
            seen.add(k)
            out.append(cfg)
            if len(out) >= n:
                break
    if len(out) < n:
        extra = codec.space.sample(n - len(out), seed=seed + 999, avoid=avoid | seen)
        out.extend(extra)
    return out


def _param_variants(base_cfg: dict, n: int, avoid: set[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    plan = PC.plan_of(base_cfg)
    out, seen = [], set()
    for _ in range(n * 12):
        groups = []
        for g in plan:
            if not g.params:
                groups.append(g)
                continue
            new_params = []
            for pname, pval in g.params:
                vals = L.PARAMS[pname][0]
                if pname not in L.STRUCTURAL and len(vals) > 1 and rng.random() < 0.45:
                    new_params.append((pname, rng.choice(vals)))
                else:
                    new_params.append((pname, pval))
            groups.append(L.Group(g.op, g.impl, tuple(new_params)))
        try:
            cand = PC.canonical_config(PC.config_of(L.canonicalize(tuple(groups))))
            k = PC.key_v2(cand)
        except ValueError:
            continue
        if k not in avoid and k not in seen:
            seen.add(k)
            out.append(cand)
            if len(out) >= n:
                break
    return out


def _default_param_plan(cfg: dict) -> dict:
    plan = PC.plan_of(cfg)
    groups = []
    for g in plan:
        if not g.params:
            groups.append(g)
            continue
        new_params = []
        for pname, pval in g.params:
            if pname in L.STRUCTURAL:
                new_params.append((pname, pval))
            else:
                vals = L.PARAMS[pname][0]
                new_params.append((pname, vals[0]))
        groups.append(L.Group(g.op, g.impl, tuple(new_params)))
    try:
        return PC.canonical_config(PC.config_of(L.canonicalize(tuple(groups))))
    except ValueError:
        return cfg


def evaluate_plan_with_pruning(
    cfg: dict,
    task_ids: Sequence[str],
    eval_task_fn: Callable[[dict, str], dict],
    completed_obs: Sequence[Observation],
    cache: MaterializationCache | None,
    *,
    use_reuse: bool,
    use_early_pruning: bool,
    mini_batch_frac: float,
    channel: str,
) -> tuple[Observation, dict[str, dict], bool]:
    n_total = len(task_ids)
    batch_size = max(5, int(round(n_total * mini_batch_frac)))
    qs, ts, ls = [], [], []
    receipts: dict[str, dict] = {}
    reused = 0
    pruned = False
    for start in range(0, n_total, batch_size):
        chunk = task_ids[start : start + batch_size]
        for tid in chunk:
            rec = eval_task_fn(cfg, tid)
            ctx_str = str(rec.get("context", ""))
            if use_reuse and cache is not None and ctx_str:
                cached = cache.lookup(tid, ctx_str)
                if cached is not None:
                    rec = {
                        **cached,
                        "retrieval_ms": rec.get(
                            "retrieval_ms", cached.get("retrieval_ms", 0.0)
                        ),
                        "reused": True,
                    }
                    reused += 1
                else:
                    cache.put(tid, ctx_str, rec)
            receipts[tid] = rec
            qs.append(float(rec["quality"]))
            ts.append(float(rec["tokens"]))
            ls.append(float(rec["latency_s"]))
        if use_early_pruning and len(qs) < n_total:
            if should_early_prune(qs, ts, ls, completed_obs):
                pruned = True
                break
    n_done = len(qs)
    q_arr = np.asarray(qs, dtype=float)
    t_arr = np.asarray(ts, dtype=float)
    l_arr = np.asarray(ls, dtype=float)
    q_se = float(q_arr.std(ddof=1) / math.sqrt(n_done)) if n_done > 1 else 0.01
    t_se = float(t_arr.std(ddof=1) / math.sqrt(n_done)) if n_done > 1 else 100.0
    l_se = float(l_arr.std(ddof=1) / math.sqrt(n_done)) if n_done > 1 else 1.0
    obs = Observation(
        config=PC.canonical_config(cfg),
        q=float(q_arr.mean()),
        t=float(t_arr.mean()),
        l=float(l_arr.mean()),
        q_se=q_se,
        t_se=t_se,
        l_se=l_se,
        complete=not pruned,
        n_tasks=n_done,
        reused_tasks=reused,
        channel=channel,
    )
    return obs, receipts, pruned


def run_coat_exploration(
    codec: PC.CodecV2,
    task_ids: Sequence[str],
    eval_task_fn: Callable[[dict, str], dict],
    cfg: ExplorationConfig,
) -> dict:
    t0 = time.monotonic()
    from coat.config import configure_cpu_threads

    configure_cpu_threads()
    space = codec.space
    fcodec = FeatureCodec(space, PC.plan_of)
    cache = MaterializationCache() if cfg.use_materialization_reuse else None
    observations: list[Observation] = []
    all_receipts: dict[str, dict[str, dict]] = {}
    measured_keys: set[str] = set()
    early_pruned_plans = 0
    skipped_tasks = 0
    channel_counts = {"init": 0, "global": 0, "llm": 0, "local": 0}
    nhv_curve = []
    cum_exec_tokens = 0.0

    def _record(plan_cfg: dict, channel: str) -> Observation:
        nonlocal early_pruned_plans, skipped_tasks, cum_exec_tokens
        can = PC.canonical_config(plan_cfg)
        k = PC.key_v2(can)
        obs, recs, pruned = evaluate_plan_with_pruning(
            can,
            task_ids,
            eval_task_fn,
            observations,
            cache,
            use_reuse=cfg.use_materialization_reuse,
            use_early_pruning=cfg.use_early_pruning and len(observations) >= 3,
            mini_batch_frac=cfg.mini_batch_frac,
            channel=channel,
        )
        observations.append(obs)
        all_receipts[k] = recs
        measured_keys.add(k)
        channel_counts[channel] = channel_counts.get(channel, 0) + 1
        if pruned:
            early_pruned_plans += 1
            skipped_tasks += len(task_ids) - obs.n_tasks
        exec_tasks = max(obs.n_tasks - obs.reused_tasks, 0)
        cum_exec_tokens += exec_tasks * obs.t
        nhv_curve.append(
            {
                "eval": len(observations),
                "cum_exec_tokens_m": round(cum_exec_tokens / 1e6, 4),
                "nhv": round(normalized_hv(observations), 4),
                "channel": channel,
                "complete": obs.complete,
            }
        )
        return obs

    init_plans: list[dict] = []
    if cfg.warm_start_configs:
        for wc in cfg.warm_start_configs:
            can = PC.canonical_config(wc)
            if PC.key_v2(can) not in {PC.key_v2(p) for p in init_plans}:
                init_plans.append(can)
    else:
        for name in ("A", "B", "C")[: cfg.n_seed_init]:
            init_plans.append(PC.config_of(L.SEEDS[name]))
        if cfg.search_mode == "param_only":
            extra = _param_variants(
                init_plans[0],
                cfg.n_sobol_init,
                {PC.key_v2(p) for p in init_plans},
                cfg.seed,
            )
        else:
            extra = _sobol_latent_candidates(
                codec, cfg.n_sobol_init, {PC.key_v2(p) for p in init_plans}, cfg.seed
            )
            if cfg.search_mode == "plan_only":
                extra = [_default_param_plan(p) for p in extra]
        for p in extra:
            if PC.key_v2(p) not in {PC.key_v2(q) for q in init_plans}:
                init_plans.append(p)

    for p in init_plans[: cfg.budget]:
        _record(p, "init")

    if (
        cfg.use_llm_proposer
        and not cfg.warm_start_configs
        and cfg.n_llm_init > 0
        and len(observations) < cfg.budget
    ):
        obj = ObjectiveSpec.from_observations(observations)
        rep = propose_with_llm(
            observations,
            obj,
            round_index=0,
            dataset=cfg.dataset,
            url=cfg.proposer_url,
            api_key=cfg.proposer_api_key,
            model=cfg.proposer_model,
            max_proposals=cfg.n_llm_init,
            offline_fallback=cfg.offline_llm_fallback,
            seed=cfg.seed,
        )
        for p in rep.proposals:
            if len(observations) >= cfg.budget:
                break
            if PC.key_v2(p) not in measured_keys:
                _record(p, "init")

    round_idx = 0
    while len(observations) < cfg.budget:
        round_idx += 1
        complete_obs = [o for o in observations if o.complete] or observations
        obj = ObjectiveSpec.from_observations(complete_obs)
        if cfg.use_structure_gp:
            gp = fit_structure_gp(
                fcodec, complete_obs, obj, seed=cfg.seed + round_idx, maxiter=100
            )
            x_base = torch.tensor(
                [fcodec.encode(o.config) for o in complete_obs], dtype=torch.double
            )
        else:
            gp = fit_latent_gp(
                codec, complete_obs, obj, seed=cfg.seed + round_idx, maxiter=100
            )
            x_base = codec.encode_many([o.config for o in complete_obs])

        pool: list[tuple[dict, str]] = []
        pool_keys: set[str] = set()

        def _add_pool(cands: Sequence[dict], tag: str) -> None:
            for c in cands:
                can = PC.canonical_config(c)
                k = PC.key_v2(can)
                if k not in measured_keys and k not in pool_keys:
                    pool_keys.add(k)
                    pool.append((can, tag))

        active_mode = cfg.search_mode
        if active_mode == "alternating":
            active_mode = (
                "plan_only" if ((round_idx - 1) // 5) % 2 == 0 else "param_only"
            )

        if active_mode == "param_only":
            best_obs = max(complete_obs, key=lambda o: o.q)
            _add_pool(
                _param_variants(
                    best_obs.config,
                    cfg.n_global_pool,
                    measured_keys,
                    cfg.seed + round_idx * 17,
                ),
                "global",
            )
        else:
            gs = _sobol_latent_candidates(
                codec, cfg.n_global_pool, measured_keys, cfg.seed + round_idx * 17
            )
            if active_mode == "plan_only":
                gs = [_default_param_plan(c) for c in gs]
            _add_pool(gs, "global")

        if cfg.use_llm_proposer and active_mode == "joint":
            rep = propose_with_llm(
                complete_obs,
                obj,
                round_index=round_idx,
                dataset=cfg.dataset,
                url=cfg.proposer_url,
                api_key=cfg.proposer_api_key,
                model=cfg.proposer_model,
                offline_fallback=cfg.offline_llm_fallback,
                seed=cfg.seed + round_idx * 31,
            )
            _add_pool(rep.proposals, "llm")

        if cfg.use_local_refinement and active_mode == "joint":
            if cfg.use_structure_gp:
                _, start_z, _ = PCN.front_and_starts(complete_obs, obj, codec.encode_z)

                def _score_fn(cfgs: Sequence[dict]) -> list[float]:
                    xc = torch.tensor(
                        [fcodec.encode(c) for c in cfgs], dtype=torch.double
                    )
                    return score_qlognehvi(
                        gp,
                        x_base,
                        xc,
                        mc_samples=min(cfg.mc_samples, 16),
                        seed=cfg.seed + round_idx,
                    )

                res = PCN.pcn_sample(
                    codec.decode_z,
                    PCN.ehvi_log_lik(_score_fn),
                    PC.key_v2,
                    start_z,
                    measured_keys,
                    seed=cfg.seed + round_idx * 53,
                    chains=cfg.pcn_chains,
                    n_steps=cfg.pcn_steps,
                    batch_size=cfg.pcn_batch,
                )
                _add_pool([s[0] for s in res.samples], "local")
            else:
                lbfgs = propose_latent_lbfgsb(
                    gp,
                    codec,
                    x_base,
                    measured_keys,
                    num_restarts=2,
                    raw_samples=16,
                    seed=cfg.seed + round_idx * 53,
                )
                _add_pool(lbfgs, "local")

        if not pool:
            _add_pool(
                space.sample(16, seed=cfg.seed + round_idx * 101, avoid=measured_keys),
                "global",
            )

        cands_only = [p[0] for p in pool]
        if cfg.use_structure_gp:
            x_cand = torch.tensor(
                [fcodec.encode(c) for c in cands_only], dtype=torch.double
            )
        else:
            x_cand = codec.encode_many(cands_only)
        scores = score_qlognehvi(
            gp, x_base, x_cand, mc_samples=cfg.mc_samples, seed=cfg.seed + round_idx
        )
        best_idx = int(np.argmax(scores))
        chosen_cfg, chosen_ch = pool[best_idx]
        _record(chosen_cfg, chosen_ch)

    return {
        "dataset": cfg.dataset,
        "observations": observations,
        "receipts": all_receipts,
        "nhv_curve": nhv_curve,
        "final_nhv": round(normalized_hv(observations), 4),
        "cum_exec_tokens_m": round(cum_exec_tokens / 1e6, 4),
        "channel_counts": channel_counts,
        "pruning": {
            "materialization": cache.summary()
            if cache is not None
            else {"hits": 0, "misses": 0, "saved_tokens": 0.0, "saved_latency_s": 0.0},
            "early_pruned_plans": early_pruned_plans,
            "skipped_tasks": skipped_tasks,
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
