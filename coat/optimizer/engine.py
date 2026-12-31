from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats.qmc import Sobol

from coat.config import load_json_config
from coat.grammar import lang as L
from coat.optimizer import pcn as PCN
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    NHVBounds,
    ObjectiveSpec,
    Observation,
    compute_nhv_bounds,
    normalized_hv,
    recompute_nhv_curve,
    score_qlognehvi,
)
from coat.optimizer.latent_gp import fit_latent_gp
from coat.optimizer.llm_proposer import propose_with_llm
from coat.optimizer.pruning import MaterializationCache, should_early_prune
from coat.optimizer.structure_gp import FeatureCodec, fit_structure_gp


PARAM_ONLY_DEFAULT_PLAN = (
    "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk "
    "FILTER filter:llm tau=0.6 cover=16 view:summary "
    "GRAPH graph:bfs depth=1 fanout=3 dir:both "
    "RERANK rerank:utility INJECT inject:topk k=5 <eos>"
)


@dataclass
class ExplorationConfig:
    dataset: str = "scienceworld"
    budget: int = 50
    n_sobol_init: int = 5
    n_seed_init: int = 3
    n_llm_init: int = 2
    n_global_pool: int = 1024
    llm_max_proposals: int = 8
    pcn_chains: int = 6
    pcn_steps: int = 16
    pcn_eta: float = 0.25
    pcn_kappa: float = 0.1
    mc_samples: int = 32
    early_pruning_z: float = 1.96
    early_pruning_min_frac: float = 0.5
    use_structure_gp: bool = True
    use_materialization_reuse: bool = True
    use_early_pruning: bool = True
    use_llm_proposer: bool = True
    use_local_refinement: bool = True
    search_mode: str = "joint"
    offline_proposer: bool = False
    proposer_url: str = ""
    proposer_api_key: str = ""
    proposer_model: str = "Qwen/Qwen3.8-27B"
    seed: int = 0
    mini_batch_frac: float = 0.05
    concurrent_episodes: int = 1
    warm_start_configs: list[dict] = field(default_factory=list)

    @classmethod
    def from_defaults(cls, **overrides) -> ExplorationConfig:
        cfg_all = load_json_config("coat_default.json")
        raw = cfg_all.get("phase2_exploration", {})
        serving = cfg_all.get("serving", {})
        default_conc = int(
            raw.get("concurrent_episodes", serving.get("concurrent_episodes", 1))
        )
        base = {
            "budget": int(raw.get("budget", 50)),
            "n_sobol_init": int(raw.get("n_sobol_init", 5)),
            "n_seed_init": int(raw.get("n_seed_init", 3)),
            "n_llm_init": int(raw.get("n_llm_init", 2)),
            "n_global_pool": int(raw.get("n_global_pool", 1024)),
            "llm_max_proposals": int(raw.get("llm_max_proposals", 8)),
            "pcn_chains": int(raw.get("pcn_chains", 6)),
            "pcn_steps": int(raw.get("pcn_steps", 16)),
            "pcn_eta": float(raw.get("pcn_eta", 0.25)),
            "pcn_kappa": float(raw.get("pcn_kappa", 0.1)),
            "early_pruning_z": float(raw.get("early_pruning_z", 1.96)),
            "early_pruning_min_frac": float(raw.get("early_pruning_min_frac", 0.5)),
            "mini_batch_frac": float(raw.get("mini_batch_frac", 0.05)),
            "concurrent_episodes": default_conc,
        }
        base.update(overrides)
        return cls(**base)


def _sobol_latent_candidates(
    codec: PC.CodecV2, n: int, avoid: set[str], seed: int
) -> list[dict]:
    from scipy.stats import norm

    d = codec.d
    sampler = Sobol(d=d, scramble=True, seed=seed)
    m = max(4, min(math.ceil(math.log2(max(n * 4, 16))), 13))
    u = np.clip(sampler.random_base2(m=m), 1e-4, 1.0 - 1e-4)
    out, seen = [], set()
    batch_sz = min(256, len(u))
    for i in range(0, len(u), batch_sz):
        z = torch.tensor(norm.ppf(u[i : i + batch_sz]), dtype=torch.double)
        for cfg in codec.decode_z(z):
            k = PC.key_v2(cfg)
            if k not in avoid and k not in seen:
                seen.add(k)
                out.append(cfg)
                if len(out) >= n:
                    return out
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
    early_pruning_z: float = 1.96,
    early_pruning_min_frac: float = 0.5,
    concurrent_episodes: int = 1,
    prepare_context_fn: Callable[[dict | None, str], dict] | None = None,
    run_agent_fn: Callable[[dict | None, str, dict], dict] | None = None,
) -> tuple[Observation, dict[str, dict], bool]:
    n_total = len(task_ids)
    batch_size = max(5, int(round(n_total * mini_batch_frac)))
    qs, ts, ls = [], [], []
    receipts: dict[str, dict] = {}
    reused = 0
    pruned = False

    def _eval_one(tid: str) -> tuple[str, dict, bool]:
        if prepare_context_fn is not None and run_agent_fn is not None:
            prepared = prepare_context_fn(cfg, tid)
            ctx_str = str(prepared.get("context", ""))
            model_name = str(prepared.get("model", "Qwen/Qwen3.8-27B"))
            dec_key = str(prepared.get("decoding_key", "temp=0.0,top_p=1.0"))
            cached = (
                cache.lookup(tid, ctx_str, model=model_name, decoding_key=dec_key)
                if (use_reuse and cache is not None and ctx_str)
                else None
            )
            if cached is not None:
                ret_tok = float(prepared.get("retrieval_tokens", 0.0))
                ret_ms = float(prepared.get("retrieval_ms", 0.0))
                agent_tok = float(
                    cached.get("agent_tokens", cached.get("tokens", 0.0))
                )
                agent_lat = float(
                    cached.get("agent_latency_s", cached.get("latency_s", 0.0))
                )
                return (
                    tid,
                    {
                        **cached,
                        "retrieval_tokens": ret_tok,
                        "retrieval_ms": ret_ms,
                        "tokens": agent_tok + ret_tok,
                        "latency_s": agent_lat + ret_ms / 1000.0,
                        "reused": True,
                    },
                    True,
                )
            rec = run_agent_fn(cfg, tid, prepared)
            rec["reused"] = False
            if use_reuse and cache is not None and ctx_str:
                cache.put(
                    tid, ctx_str, rec, model=model_name, decoding_key=dec_key
                )
            return tid, rec, False

        rec = eval_task_fn(cfg, tid)
        ctx_str = str(rec.get("context", ""))
        model_name = str(rec.get("model", "Qwen/Qwen3.8-27B"))
        dec_key = str(rec.get("decoding_key", "temp=0.0,top_p=1.0"))
        if use_reuse and cache is not None and ctx_str:
            cached = cache.lookup(tid, ctx_str, model=model_name, decoding_key=dec_key)
            if cached is not None:
                return (
                    tid,
                    {
                        **cached,
                        "retrieval_ms": rec.get(
                            "retrieval_ms", cached.get("retrieval_ms", 0.0)
                        ),
                        "reused": True,
                    },
                    True,
                )
            cache.put(tid, ctx_str, rec, model=model_name, decoding_key=dec_key)
        return tid, rec, False

    for start in range(0, n_total, batch_size):
        chunk = task_ids[start : start + batch_size]
        if concurrent_episodes > 1 and len(chunk) > 1:
            with ThreadPoolExecutor(max_workers=min(concurrent_episodes, len(chunk))) as ex:
                chunk_results = list(ex.map(_eval_one, chunk))
        else:
            chunk_results = [_eval_one(tid) for tid in chunk]
        for tid, rec, was_reused in chunk_results:
            if was_reused:
                reused += 1
            receipts[tid] = rec
            qs.append(float(rec["quality"]))
            ts.append(float(rec["tokens"]))
            ls.append(float(rec["latency_s"]))
        if use_early_pruning and len(qs) < n_total:
            if should_early_prune(
                qs,
                ts,
                ls,
                completed_obs,
                n_total=n_total,
                min_frac=early_pruning_min_frac,
                z_score=early_pruning_z,
            ):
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
    nhv_bounds: NHVBounds | None = None,
    *,
    prepare_context_fn: Callable[[dict | None, str], dict] | None = None,
    run_agent_fn: Callable[[dict | None, str, dict], dict] | None = None,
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
            use_early_pruning=(
                cfg.use_early_pruning and channel != "init" and len(observations) >= 3
            ),
            mini_batch_frac=1.0 if channel == "init" else cfg.mini_batch_frac,
            channel=channel,
            early_pruning_z=cfg.early_pruning_z,
            early_pruning_min_frac=cfg.early_pruning_min_frac,
            concurrent_episodes=cfg.concurrent_episodes,
            prepare_context_fn=prepare_context_fn,
            run_agent_fn=run_agent_fn,
        )
        observations.append(obs)
        all_receipts[k] = recs
        measured_keys.add(k)
        channel_counts[channel] = channel_counts.get(channel, 0) + 1
        if pruned:
            early_pruned_plans += 1
            skipped_tasks += len(task_ids) - obs.n_tasks
        # Exact executed token accounting: reused tasks pay retrieval tokens only;
        # non-reused tasks pay full retrieval + agent tokens.
        exec_plan_tokens = sum(
            float(r.get("retrieval_tokens", 0.0))
            if r.get("reused")
            else float(r["tokens"])
            for r in recs.values()
        )
        cum_exec_tokens += exec_plan_tokens
        nhv_curve.append(
            {
                "eval": len(observations),
                "cum_exec_tokens_m": round(cum_exec_tokens / 1e6, 4),
                "nhv": 0.0,
                "channel": channel,
                "complete": obs.complete,
            }
        )
        return obs

    param_only_base = PC.canonical_config({PC.PLAN_FIELD: PARAM_ONLY_DEFAULT_PLAN})
    init_plans: list[dict] = []
    if cfg.warm_start_configs:
        for wc in cfg.warm_start_configs:
            can = PC.canonical_config(wc)
            if PC.key_v2(can) not in {PC.key_v2(p) for p in init_plans}:
                init_plans.append(can)
    elif cfg.search_mode == "param_only":
        init_plans.append(param_only_base)
        n_extra = max(cfg.n_seed_init + cfg.n_sobol_init + cfg.n_llm_init - 1, 1)
        extra = _param_variants(
            param_only_base,
            n_extra,
            {PC.key_v2(param_only_base)},
            cfg.seed,
        )
        for p in extra:
            if PC.key_v2(p) not in {PC.key_v2(q) for q in init_plans}:
                init_plans.append(p)
    else:
        for name in ("A", "B", "C")[: cfg.n_seed_init]:
            init_plans.append(PC.config_of(L.SEEDS[name]))
        # Keep total n_0 = n_seed_init + n_sobol_init + n_llm_init constant when LLM proposer is off
        n_sobol_draw = (
            cfg.n_sobol_init
            if (cfg.use_llm_proposer and cfg.search_mode not in ("plan_only", "param_only"))
            else cfg.n_sobol_init + cfg.n_llm_init
        )
        extra = _sobol_latent_candidates(
            codec, n_sobol_draw, {PC.key_v2(p) for p in init_plans}, cfg.seed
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
        and cfg.search_mode not in ("param_only", "plan_only")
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
            offline_fallback=cfg.offline_proposer,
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

        gs_cands: list[dict] = []
        llm_cands: list[dict] = []

        if active_mode == "param_only":
            anchor_cfg = (
                param_only_base
                if cfg.search_mode == "param_only"
                else max(complete_obs, key=lambda o: o.q).config
            )
            gs_cands = _param_variants(
                anchor_cfg,
                cfg.n_global_pool,
                measured_keys,
                cfg.seed + round_idx * 17,
            )
            _add_pool(gs_cands, "global")
        else:
            gs_cands = _sobol_latent_candidates(
                codec, cfg.n_global_pool, measured_keys, cfg.seed + round_idx * 17
            )
            if active_mode == "plan_only":
                gs_cands = [_default_param_plan(c) for c in gs_cands]
            _add_pool(gs_cands, "global")

        if cfg.use_llm_proposer and active_mode in ("joint", "plan_only"):
            rep = propose_with_llm(
                observations,
                obj,
                round_index=round_idx,
                dataset=cfg.dataset,
                url=cfg.proposer_url,
                api_key=cfg.proposer_api_key,
                model=cfg.proposer_model,
                max_proposals=cfg.llm_max_proposals,
                offline_fallback=cfg.offline_proposer,
                seed=cfg.seed + round_idx * 31,
            )
            llm_cands = list(rep.proposals)
            if active_mode == "plan_only":
                llm_cands = [_default_param_plan(c) for c in llm_cands]
            _add_pool(llm_cands, "llm")

        if cfg.use_local_refinement and active_mode == "joint":
            def _score_fn(cfgs: Sequence[dict]) -> list[float]:
                if not cfgs:
                    return []
                if cfg.use_structure_gp:
                    xc = torch.tensor(
                        [fcodec.encode(c) for c in cfgs], dtype=torch.double
                    )
                else:
                    xc = codec.encode_many(cfgs)
                return score_qlognehvi(
                    gp,
                    x_base,
                    xc,
                    mc_samples=min(cfg.mc_samples, 16),
                    seed=cfg.seed + round_idx,
                )

            gs_scores = _score_fn(gs_cands) if gs_cands else []
            llm_scores = _score_fn(llm_cands) if llm_cands else []
            _, start_z, _ = PCN.select_starting_points(
                gs_cands,
                gs_scores,
                llm_cands,
                llm_scores,
                complete_obs,
                obj,
                codec.encode_z,
                PC.key_v2,
                n_starts=cfg.pcn_chains,
                max_gs=2,
                max_llm=2,
            )

            res = PCN.pcn_sample(
                codec.decode_z,
                PCN.ehvi_log_lik(_score_fn, temperature=cfg.pcn_kappa),
                PC.key_v2,
                start_z,
                measured_keys,
                seed=cfg.seed + round_idx * 53,
                chains=cfg.pcn_chains,
                n_steps=cfg.pcn_steps,
                eta=cfg.pcn_eta,
            )
            _add_pool([s[0] for s in res.samples], "local")

        if not pool:
            break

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

    bounds = nhv_bounds if nhv_bounds is not None else compute_nhv_bounds([observations])
    nhv_curve = recompute_nhv_curve(observations, nhv_curve, bounds)
    return {
        "dataset": cfg.dataset,
        "observations": observations,
        "receipts": all_receipts,
        "nhv_curve": nhv_curve,
        "final_nhv": round(normalized_hv(observations, bounds=bounds), 4),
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
