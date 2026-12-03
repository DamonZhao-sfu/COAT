from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch

from coat.grammar import lang as L
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    ObjectiveSpec,
    Observation,
    normalized_hv,
    score_qlognehvi,
    score_qlognparego,
)
from coat.optimizer.engine import evaluate_plan_with_pruning
from coat.optimizer.llm_proposer import propose_with_llm
from coat.optimizer.structure_gp import FeatureCodec, fit_structure_gp


def _plan_from_discrete_dict(d: dict) -> dict:
    toks = [
        "Q",
        "VECTOR",
        d["b1_vec"],
        f"col:{d['b1_col']}",
        f"n={int(d['b1_n'])}",
        f"vthr={float(d['b1_vthr'])}",
        "JOIN",
        "join:fk",
    ]
    g = d.get("graph_impl", "none")
    if g != "none":
        toks += [
            "GRAPH",
            g,
            f"depth={int(d['graph_depth'])}",
            f"fanout={int(d['graph_fanout'])}",
            f"dir:{d['graph_dir']}",
        ]
        if g == "graph:beam":
            toks.append(f"width={int(d['graph_width'])}")
    fo = d.get("filt_out", "none")
    if fo != "none":
        toks += ["FILTER", "filter:outcome", f"outcome:{fo}"]
    fm = d.get("filt_ms", "none")
    if fm != "none":
        toks += ["FILTER", "filter:max_steps", f"maxsteps={int(fm)}"]
    rr = d.get("rerank_impl", "none")
    if rr != "none":
        toks += ["RERANK", rr]
        if rr == "rerank:llm":
            toks += [f"cover={int(d['llm_cover'])}", f"view:{d['llm_view']}"]
    mp = d.get("map_impl", "none")
    if mp != "none":
        toks += ["MAP", mp]
        if mp == "map:step_window":
            toks.append(f"window={int(d['map_window'])}")
    inj = d["inject_impl"]
    if inj == "inject:topk":
        toks += ["INJECT", "inject:topk", f"k={int(d['inject_k'])}"]
    else:
        toks += ["INJECT", "inject:budget", f"budget={int(d['inject_budget'])}"]
    toks.append(L.EOS)
    return PC.config_of(L.canonicalize(L.parse(toks)))


def _run_loop(
    method: str,
    task_ids: Sequence[str],
    eval_task_fn: Callable[[dict, str], dict],
    propose_next_fn: Callable[[list[Observation], set[str], int], dict],
    *,
    budget: int,
    seed: int,
    init_configs: Sequence[dict] = (),
) -> dict:
    t0 = time.monotonic()
    from coat.config import configure_cpu_threads

    configure_cpu_threads()
    space = PC.SpaceV2()
    observations: list[Observation] = []
    all_receipts: dict[str, dict[str, dict]] = {}
    measured: set[str] = set()
    nhv_curve = []
    cum_tok = 0.0

    def _eval(cfg: dict, ch: str) -> None:
        nonlocal cum_tok
        can = PC.canonical_config(cfg)
        k = PC.key_v2(can)
        obs, recs, _ = evaluate_plan_with_pruning(
            can,
            task_ids,
            eval_task_fn,
            observations,
            None,
            use_reuse=False,
            use_early_pruning=False,
            mini_batch_frac=1.0,
            channel=ch,
        )
        observations.append(obs)
        all_receipts[k] = recs
        measured.add(k)
        cum_tok += obs.n_tasks * obs.t
        nhv_curve.append(
            {
                "eval": len(observations),
                "cum_exec_tokens_m": round(cum_tok / 1e6, 4),
                "nhv": round(normalized_hv(observations), 4),
            }
        )

    seeds = (
        list(init_configs)
        if init_configs
        else [PC.config_of(L.SEEDS[n]) for n in ("A", "B", "C")]
    )
    for s in seeds[:budget]:
        if PC.key_v2(s) not in measured:
            _eval(s, "init")

    rnd = 0
    while len(observations) < budget:
        rnd += 1
        cand = propose_next_fn(observations, measured, rnd)
        if PC.key_v2(cand) in measured:
            fallback = space.sample(1, seed=seed + rnd * 131, avoid=measured)
            if not fallback:
                break
            cand = fallback[0]
        _eval(cand, method)

    return {
        "method": method,
        "observations": observations,
        "receipts": all_receipts,
        "nhv_curve": nhv_curve,
        "final_nhv": round(normalized_hv(observations), 4),
        "cum_exec_tokens_m": round(cum_tok / 1e6, 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def run_sobol_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
) -> dict:
    space = PC.SpaceV2()

    def _propose(obs, measured, rnd):
        return space.sample(1, seed=seed + rnd * 17, avoid=measured)[0]

    return _run_loop(
        "sobol",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
    )


def run_motpe_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(
        directions=["maximize", "minimize", "minimize"], sampler=sampler
    )
    space = PC.SpaceV2()

    def _sample_trial(trial: optuna.Trial) -> dict:
        d = {
            "b1_vec": trial.suggest_categorical(
                "b1_vec", ["vector:hnsw", "vector:ivf"]
            ),
            "b1_col": trial.suggest_categorical("b1_col", ["task", "step"]),
            "b1_n": trial.suggest_categorical("b1_n", [4, 8, 16, 32, 64, 128]),
            "b1_vthr": trial.suggest_categorical("b1_vthr", [0.0, 0.5, 0.6, 0.7]),
            "graph_impl": trial.suggest_categorical(
                "graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
            ),
            "filt_out": trial.suggest_categorical(
                "filt_out", ["none", "success", "failure"]
            ),
            "filt_ms": trial.suggest_categorical("filt_ms", ["none", "10", "20", "40"]),
            "rerank_impl": trial.suggest_categorical(
                "rerank_impl",
                [
                    "none",
                    "rerank:utility",
                    "rerank:colbert",
                    "rerank:cross",
                    "rerank:llm",
                ],
            ),
            "map_impl": trial.suggest_categorical(
                "map_impl",
                [
                    "none",
                    "map:compact",
                    "map:drop_thought",
                    "map:action_obs",
                    "map:actions",
                    "map:step_window",
                ],
            ),
            "inject_impl": trial.suggest_categorical(
                "inject_impl", ["inject:topk", "inject:budget"]
            ),
        }
        if d["graph_impl"] != "none":
            d["graph_depth"] = trial.suggest_categorical(
                "graph_depth", [1, 2, 3, 4, 5, 6]
            )
            d["graph_fanout"] = trial.suggest_categorical(
                "graph_fanout", [1, 2, 3, 4, 5, 6]
            )
            d["graph_dir"] = trial.suggest_categorical(
                "graph_dir", ["forward", "backward", "both"]
            )
            if d["graph_impl"] == "graph:beam":
                d["graph_width"] = trial.suggest_categorical(
                    "graph_width", [1, 2, 4, 8]
                )
        if d["rerank_impl"] == "rerank:llm":
            d["llm_cover"] = trial.suggest_categorical("llm_cover", [4, 8, 16, 32])
            d["llm_view"] = trial.suggest_categorical(
                "llm_view", ["task", "summary", "actions", "action_obs", "full"]
            )
        if d["map_impl"] == "map:step_window":
            d["map_window"] = trial.suggest_categorical("map_window", [3, 5, 8])
        if d["inject_impl"] == "inject:topk":
            d["inject_k"] = trial.suggest_categorical("inject_k", [3, 5, 8, 10])
        else:
            d["inject_budget"] = trial.suggest_categorical(
                "inject_budget", [4096, 8192, 16384, 32768]
            )
        return _plan_from_discrete_dict(d)

    pending: dict[int, optuna.Trial] = {}

    def _propose(obs, measured, rnd):
        if (rnd - 1) in pending and obs:
            last = obs[-1]
            study.tell(pending.pop(rnd - 1), [last.q, last.t, last.l])
        for _ in range(16):
            tr = study.ask()
            try:
                cand = _sample_trial(tr)
            except ValueError:
                study.tell(tr, state=optuna.trial.TrialState.PRUNED)
                continue
            if PC.key_v2(cand) not in measured:
                pending[rnd] = tr
                return cand
            study.tell(tr, state=optuna.trial.TrialState.PRUNED)
        return space.sample(1, seed=seed + rnd * 29, avoid=measured)[0]

    return _run_loop(
        "mo_tpe",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
    )


def run_smac3_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
) -> dict:
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)
    try:
        from ConfigSpace import Categorical, ConfigurationSpace, InCondition
        from ConfigSpace.hyperparameters import OrdinalHyperparameter
        from smac import HyperparameterOptimizationFacade as HPO
        from smac import Scenario
        from smac.multi_objective.parego import ParEGO
        from smac.runhistory.dataclasses import TrialInfo, TrialValue

        has_smac = True
    except ImportError:
        has_smac = False

    if not has_smac:
        from sklearn.ensemble import RandomForestRegressor

        def _rf_parego(obs, measured, rnd):
            x_tr = np.array([fcodec.encode(o.config) for o in obs], dtype=float)
            obj = ObjectiveSpec.from_observations(obs)
            y_tr, _ = obj.tensors(obs)
            y_np = y_tr.numpy()
            rng = np.random.default_rng(seed + rnd)
            w = rng.dirichlet([1.0, 1.0, 1.0])
            z_star = y_np.max(axis=0)
            scal = -np.max(w * (z_star - y_np), axis=1) - 0.05 * np.sum(
                w * (z_star - y_np), axis=1
            )
            rf = RandomForestRegressor(n_estimators=64, random_state=seed + rnd)
            rf.fit(x_tr, scal)
            pool = space.sample(64, seed=seed + rnd * 37, avoid=measured)
            x_pool = np.array([fcodec.encode(c) for c in pool], dtype=float)
            preds = np.stack([t.predict(x_pool) for t in rf.estimators_], axis=0)
            score = preds.mean(axis=0) + 0.5 * preds.std(axis=0)
            return pool[int(np.argmax(score))]

        return _run_loop(
            "smac3",
            task_ids,
            eval_task_fn,
            _rf_parego,
            budget=budget,
            seed=seed,
            init_configs=init_configs,
        )

    cs = ConfigurationSpace(seed=seed)
    b1_vec = Categorical("b1_vec", ["vector:hnsw", "vector:ivf"])
    b1_col = Categorical("b1_col", ["task", "step"])
    b1_n = OrdinalHyperparameter("b1_n", sequence=[4, 8, 16, 32, 64, 128])
    b1_vthr = OrdinalHyperparameter("b1_vthr", sequence=[0.0, 0.5, 0.6, 0.7])
    graph_impl = Categorical(
        "graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
    )
    graph_depth = OrdinalHyperparameter("graph_depth", sequence=[1, 2, 3, 4, 5, 6])
    graph_fanout = OrdinalHyperparameter("graph_fanout", sequence=[1, 2, 3, 4, 5, 6])
    graph_dir = Categorical("graph_dir", ["forward", "backward", "both"])
    graph_width = OrdinalHyperparameter("graph_width", sequence=[1, 2, 4, 8])
    filt_out = Categorical("filt_out", ["none", "success", "failure"])
    filt_ms = Categorical("filt_ms", ["none", "10", "20", "40"])
    rerank_impl = Categorical(
        "rerank_impl",
        ["none", "rerank:utility", "rerank:colbert", "rerank:cross", "rerank:llm"],
    )
    map_impl = Categorical(
        "map_impl",
        [
            "none",
            "map:compact",
            "map:drop_thought",
            "map:action_obs",
            "map:actions",
            "map:step_window",
        ],
    )
    map_window = OrdinalHyperparameter("map_window", sequence=[3, 5, 8])
    llm_cover = OrdinalHyperparameter("llm_cover", sequence=[4, 8, 16, 32])
    llm_view = Categorical(
        "llm_view", ["task", "summary", "actions", "action_obs", "full"]
    )
    inject_impl = Categorical("inject_impl", ["inject:topk", "inject:budget"])
    inject_k = OrdinalHyperparameter("inject_k", sequence=[3, 5, 8, 10])
    inject_budget = OrdinalHyperparameter(
        "inject_budget", sequence=[4096, 8192, 16384, 32768]
    )
    cs.add(
        [
            b1_vec,
            b1_col,
            b1_n,
            b1_vthr,
            graph_impl,
            graph_depth,
            graph_fanout,
            graph_dir,
            graph_width,
            filt_out,
            filt_ms,
            rerank_impl,
            map_impl,
            map_window,
            llm_cover,
            llm_view,
            inject_impl,
            inject_k,
            inject_budget,
        ]
    )
    cs.add(
        [
            InCondition(
                graph_depth, graph_impl, ["graph:bfs", "graph:best_first", "graph:beam"]
            ),
            InCondition(
                graph_fanout,
                graph_impl,
                ["graph:bfs", "graph:best_first", "graph:beam"],
            ),
            InCondition(
                graph_dir, graph_impl, ["graph:bfs", "graph:best_first", "graph:beam"]
            ),
            InCondition(graph_width, graph_impl, ["graph:beam"]),
            InCondition(map_window, map_impl, ["map:step_window"]),
            InCondition(llm_cover, rerank_impl, ["rerank:llm"]),
            InCondition(llm_view, rerank_impl, ["rerank:llm"]),
            InCondition(inject_k, inject_impl, ["inject:topk"]),
            InCondition(inject_budget, inject_impl, ["inject:budget"]),
        ]
    )

    tmpdir = tempfile.TemporaryDirectory()
    scenario = Scenario(
        cs,
        objectives=["neg_q", "ln_t", "ln_l"],
        n_trials=budget + 10,
        seed=seed,
        output_directory=tmpdir.name,
        deterministic=True,
    )
    smac = HPO(
        scenario,
        lambda c, seed=0: {"neg_q": 0.0, "ln_t": 0.0, "ln_l": 0.0},
        multi_objective_algorithm=ParEGO(scenario),
        overwrite=True,
    )
    last_info: list[TrialInfo] = []

    def _smac_propose(obs, measured, rnd):
        if last_info and obs:
            o = obs[-1]
            smac.tell(
                last_info.pop(),
                TrialValue(
                    cost=[-o.q, math.log(max(o.t, 1.0)), math.log(max(o.l, 1e-3))]
                ),
            )
        for _ in range(16):
            info = smac.ask()
            d = {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in dict(info.config).items()
            }
            try:
                cand = _plan_from_discrete_dict(d)
            except ValueError:
                smac.tell(info, TrialValue(cost=[0.0, 20.0, 10.0]))
                continue
            if PC.key_v2(cand) not in measured:
                last_info.append(info)
                return cand
            smac.tell(info, TrialValue(cost=[0.0, 20.0, 10.0]))
        return space.sample(1, seed=seed + rnd * 41, avoid=measured)[0]

    try:
        return _run_loop(
            "smac3",
            task_ids,
            eval_task_fn,
            _smac_propose,
            budget=budget,
            seed=seed,
            init_configs=init_configs,
        )
    finally:
        tmpdir.cleanup()


def run_discrete_gp_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    acquisition: str = "qlognehvi",
    budget: int = 50,
    pool_size: int = 64,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
) -> dict:
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        obj = ObjectiveSpec.from_observations(obs)
        gp = fit_structure_gp(fcodec, obs, obj, seed=seed + rnd, maxiter=80)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in obs], dtype=torch.double
        )
        pool = space.sample(pool_size, seed=seed + rnd * 23, avoid=measured)
        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        if acquisition == "qlognparego":
            scores = score_qlognparego(
                gp, x_base, x_cand, seed=seed + rnd, mc_samples=16
            )
        else:
            scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=16)
        return pool[int(np.argmax(scores))]

    name = f"discrete_gp_{acquisition}"
    return _run_loop(
        name,
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
    )


def run_llm_decoder_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    dataset: str = "scienceworld",
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    url: str = "",
    api_key: str = "",
    model: str = "Qwen/Qwen3.8-27B",
    offline_fallback: bool = True,
) -> dict:
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        obj = ObjectiveSpec.from_observations(obs)
        gp = fit_structure_gp(fcodec, obs, obj, seed=seed + rnd, maxiter=80)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in obs], dtype=torch.double
        )
        rep = propose_with_llm(
            obs,
            obj,
            round_index=rnd,
            dataset=dataset,
            url=url,
            api_key=api_key,
            model=model,
            max_proposals=8,
            offline_fallback=offline_fallback,
            seed=seed + rnd * 47,
        )
        pool = [c for c in rep.proposals if PC.key_v2(c) not in measured]
        if not pool:
            pool = space.sample(8, seed=seed + rnd * 59, avoid=measured)
        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=16)
        return pool[int(np.argmax(scores))]

    return _run_loop(
        "llm_decoder",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
    )
