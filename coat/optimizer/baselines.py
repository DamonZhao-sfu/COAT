from __future__ import annotations

import math
import random
import tempfile
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
from scipy.stats.qmc import Sobol

from coat.grammar import lang as L
from coat.optimizer import space as PC
from coat.optimizer.acquisition import (
    NHVBounds,
    ObjectiveSpec,
    Observation,
    compute_nhv_bounds,
    normalized_hv,
    recompute_nhv_curve,
    score_qlognehvi,
    score_qlognparego,
)
from coat.optimizer.engine import evaluate_plan_with_pruning
from coat.optimizer.llm_proposer import propose_with_llm
from coat.optimizer.pruning import MaterializationCache
from coat.optimizer.structure_gp import (
    FeatureCodec,
    fit_discrete_matern_gp,
    fit_structure_gp,
)
from coat.router.pruning import strict_front_3d


LLM_COVER_VALUES = [4, 8, 16, 32, 64, 256]
LLM_VIEW_VALUES = ["task", "summary", "actions", "action_obs", "full"]


def _discrete_dict_from_plan(cfg: dict) -> dict | None:
    """Best-effort projection of any canonical plan into the discrete baseline dict
    so MO-TPE and SMAC3 can warm-start from the shared n_0 initial evaluations.
    """
    try:
        plan = PC.plan_of(cfg)
    except Exception:
        return None
    branches: list[list[L.Group]] = []
    post: list[L.Group] = []
    cur: list[L.Group] = []
    merged = False
    merge_join = "join:key_session"
    for g in plan:
        if g.op == L.Q:
            if cur:
                branches.append(cur)
            cur = []
            continue
        if g.op == "JOIN" and g.impl and L.IMPL[g.impl].arity == 2:
            if cur:
                branches.append(cur)
                cur = []
            merged = True
            merge_join = g.impl
            continue
        if merged:
            post.append(g)
        else:
            cur.append(g)
    if not merged and cur:
        branches.append(cur)
    if not branches:
        return None

    def _branch_fields(grps: list[L.Group], prefix: str) -> dict:
        out: dict = {
            f"{prefix}_subgoals": "none",
            f"{prefix}_vec": "vector:hnsw",
            f"{prefix}_col": "task",
            f"{prefix}_n": 16,
            f"{prefix}_vthr": 0.0,
            f"{prefix}_graph_pos": "after_fk",
            f"{prefix}_graph_impl": "none",
            f"{prefix}_filt_out": "none",
            f"{prefix}_filt_ms": "none",
        }
        seen_fk = False
        for g in grps:
            p = dict(g.params)
            if g.impl == "map:subgoals":
                out[f"{prefix}_subgoals"] = "subgoals"
            elif g.op == "VECTOR" and g.impl:
                out[f"{prefix}_vec"] = g.impl
                out[f"{prefix}_col"] = str(p.get("col", "task"))
                out[f"{prefix}_n"] = int(p.get("n", 16))
                out[f"{prefix}_vthr"] = float(p.get("vthr", 0.0))
            elif g.op == "JOIN" and g.impl == "join:fk":
                seen_fk = True
            elif g.op == "GRAPH" and g.impl:
                out[f"{prefix}_graph_impl"] = g.impl
                out[f"{prefix}_graph_pos"] = "after_fk" if seen_fk else "before_fk"
                g_depth = int(p.get("depth", 1))
                g_fanout = int(p.get("fanout", 3))
                g_dir = str(p.get("dir", "forward"))
                if prefix == "b1":
                    out["graph_impl"] = g.impl
                    out["graph_depth"] = g_depth
                    out["graph_fanout"] = g_fanout
                    out["graph_dir"] = g_dir
                    if g.impl == "graph:beam":
                        out["graph_width"] = int(p.get("width", 4))
                else:
                    out["b2_graph_depth"] = g_depth
                    out["b2_graph_fanout"] = g_fanout
                    out["b2_graph_dir"] = g_dir
                    if g.impl == "graph:beam":
                        out["b2_graph_width"] = int(p.get("width", 4))
            elif g.impl == "filter:outcome":
                out[f"{prefix}_filt_out"] = str(p.get("outcome", "success"))
                if prefix == "b1":
                    out["filt_out"] = str(p.get("outcome", "success"))
            elif g.impl == "filter:max_steps":
                out[f"{prefix}_filt_ms"] = str(int(p.get("maxsteps", 20)))
                if prefix == "b1":
                    out["filt_ms"] = str(int(p.get("maxsteps", 20)))
        return out

    d: dict = {
        "n_branches": 2 if len(branches) >= 2 else 1,
        "b1_graph_pos": "after_fk",
        "post_order": "filter_first",
        "graph_impl": "none",
        "filt_out": "none",
        "filt_ms": "none",
        "filt_llm": "none",
        "rerank_impl": "none",
        "map_impl": "none",
        "llm_cover": 16,
        "llm_view": "summary",
        "inject_impl": "inject:topk",
        "inject_k": 5,
    }
    d.update(_branch_fields(branches[0], "b1"))
    if d["n_branches"] == 2:
        b2f = _branch_fields(branches[1], "b2")
        d.update(b2f)
        d["merge_join"] = merge_join
    scan_tail = post if merged else branches[0]
    seen_rerank = False
    for g in scan_tail:
        p = dict(g.params)
        if g.impl == "filter:llm":
            if seen_rerank:
                d["post_order"] = "rerank_first"
            d["filt_llm"] = str(float(p.get("tau", 0.6)))
            d["llm_cover"] = int(p.get("cover", 16))
            d["llm_view"] = str(p.get("view", "summary"))
        elif g.op == "RERANK" and g.impl:
            seen_rerank = True
            d["rerank_impl"] = g.impl
            if g.impl == "rerank:llm":
                d["llm_cover"] = int(p.get("cover", 16))
                d["llm_view"] = str(p.get("view", "summary"))
        elif g.op == "MAP" and g.impl and g.impl != "map:subgoals":
            d["map_impl"] = g.impl
            if g.impl == "map:step_window":
                d["map_window"] = int(p.get("window", 5))
            if g.impl in ("map:extract", "map:summary", "map:first_div"):
                d["llm_cover"] = int(p.get("cover", 16))
                d["llm_view"] = str(p.get("view", "summary"))
        elif g.op == "INJECT" and g.impl:
            d["inject_impl"] = g.impl
            if g.impl == "inject:topk":
                d["inject_k"] = int(p.get("k", 5))
                d.pop("inject_budget", None)
            else:
                d["inject_budget"] = int(p.get("budget", 8192))
                d.pop("inject_k", None)
    return d


def _plan_from_discrete_dict(d: dict) -> dict:
    """Decode a full conditional discrete dictionary (1-branch or 2-branch,
    including semantic filter/map/join operators) into a canonical valid plan.
    """
    n_branches = int(d.get("n_branches", 1))
    llm_cov = int(d.get("llm_cover", 16))
    llm_view = str(d.get("llm_view", "summary"))
    llm_used = 0
    op_used = 0

    def _emit_branch(prefix: str, max_branch_ops: int) -> tuple[list[str], int]:
        nonlocal llm_used, op_used
        btoks = ["Q"]
        b_ops = 0
        b_filters = 0
        if (
            d.get(f"{prefix}_subgoals", "none") == "subgoals"
            and llm_used < L.MAX_LLM
            and b_ops + 3 <= max_branch_ops
        ):
            btoks += ["MAP", "map:subgoals"]
            llm_used += 1
            b_ops += 1
        col_name = str(d[f"{prefix}_col"])
        btoks += [
            "VECTOR",
            d[f"{prefix}_vec"],
            f"col:{col_name}",
            f"n={int(d[f'{prefix}_n'])}",
            f"vthr={float(d[f'{prefix}_vthr'])}",
        ]
        b_ops += 1
        g = d.get(f"{prefix}_graph_impl", d.get("graph_impl", "none"))
        # Grammar only permits GRAPH -> JOIN(fk) on task-level seeds; step-level seeds must JOIN(fk) first.
        graph_before_fk = (
            d.get(f"{prefix}_graph_pos", "after_fk") == "before_fk"
            and col_name != "step"
        )

        def _emit_graph(on_step: bool) -> None:
            nonlocal b_ops
            if g != "none" and b_ops < max_branch_ops:
                g_impl = "graph:bfs" if on_step else g
                btoks.extend(
                    [
                        "GRAPH",
                        g_impl,
                        f"depth={int(d.get(f'{prefix}_graph_depth', d.get('graph_depth', 1)))}",
                    ]
                )
                if not on_step:
                    btoks.append(
                        f"fanout={int(d.get(f'{prefix}_graph_fanout', d.get('graph_fanout', 3)))}"
                    )
                btoks.append(
                    f"dir:{d.get(f'{prefix}_graph_dir', d.get('graph_dir', 'forward'))}"
                )
                if g_impl == "graph:beam" and not on_step:
                    btoks.append(
                        f"width={int(d.get(f'{prefix}_graph_width', d.get('graph_width', 4)))}"
                    )
                b_ops += 1

        if graph_before_fk:
            _emit_graph(on_step=(col_name == "step"))
        btoks += ["JOIN", "join:fk"]
        b_ops += 1
        if not graph_before_fk:
            _emit_graph(on_step=False)
        fo = d.get(f"{prefix}_filt_out", d.get("filt_out", "none"))
        if fo != "none" and b_ops < max_branch_ops and b_filters < L.CHAIN_CAP["FILTER"]:
            btoks += ["FILTER", "filter:outcome", f"outcome:{fo}"]
            b_ops += 1
            b_filters += 1
        fm = d.get(f"{prefix}_filt_ms", d.get("filt_ms", "none"))
        if fm != "none" and b_ops < max_branch_ops and b_filters < L.CHAIN_CAP["FILTER"]:
            btoks += ["FILTER", "filter:max_steps", f"maxsteps={int(fm)}"]
            b_ops += 1
            b_filters += 1
        op_used += b_ops
        return btoks, b_filters

    if n_branches == 2:
        b1_toks, _ = _emit_branch("b1", 4)
        b2_toks, _ = _emit_branch("b2", 4)
        toks = b1_toks + b2_toks
        tail_filters = 0
        mj = str(d.get("merge_join", "join:key_session"))
        if mj == "join:llm" and llm_used < L.MAX_LLM:
            toks += ["JOIN", "join:llm", f"cover={llm_cov}", f"view:{llm_view}"]
            llm_used += 1
            out_typ = "pair"
        elif mj == "join:key_pair":
            toks += ["JOIN", "join:key_pair"]
            out_typ = "pair"
        else:
            toks += ["JOIN", "join:key_session"]
            out_typ = "session"
        op_used += 1
    else:
        toks, tail_filters = _emit_branch("b1", 6)
        out_typ = "session"

    f_llm = d.get("filt_llm", "none")
    rr = d.get("rerank_impl", "none")
    rerank_first = d.get("post_order", "filter_first") == "rerank_first"

    def _emit_f_llm() -> None:
        nonlocal llm_used, op_used, tail_filters
        if (
            f_llm != "none"
            and llm_used < L.MAX_LLM
            and op_used < L.MAX_OPS
            and tail_filters < L.CHAIN_CAP["FILTER"]
        ):
            toks.extend(
                [
                    "FILTER",
                    "filter:llm",
                    f"tau={float(f_llm)}",
                    f"cover={llm_cov}",
                    f"view:{llm_view}",
                ]
            )
            llm_used += 1
            op_used += 1
            tail_filters += 1

    def _emit_rerank() -> None:
        nonlocal llm_used, op_used
        if rr != "none" and op_used < L.MAX_OPS:
            r_impl = rr
            if out_typ == "pair" and r_impl in ("rerank:utility", "rerank:colbert"):
                r_impl = "rerank:cross"
            if r_impl == "rerank:llm":
                if llm_used < L.MAX_LLM:
                    toks.extend(
                        ["RERANK", r_impl, f"cover={llm_cov}", f"view:{llm_view}"]
                    )
                    llm_used += 1
                    op_used += 1
            else:
                toks.extend(["RERANK", r_impl])
                op_used += 1

    if rerank_first:
        _emit_rerank()
        _emit_f_llm()
    else:
        _emit_f_llm()
        _emit_rerank()

    mp = d.get("map_impl", "none")
    if mp != "none" and op_used < L.MAX_OPS:
        if out_typ == "pair":
            if mp == "map:first_div" and llm_used < L.MAX_LLM:
                toks += ["MAP", "map:first_div", f"cover={llm_cov}", f"view:{llm_view}"]
                llm_used += 1
                op_used += 1
        else:
            if mp == "map:first_div":
                mp = "map:extract"
            if mp in ("map:extract", "map:summary"):
                if llm_used < L.MAX_LLM:
                    toks += ["MAP", mp, f"cover={llm_cov}", f"view:{llm_view}"]
                    llm_used += 1
                    op_used += 1
            elif mp == "map:step_window":
                toks += ["MAP", mp, f"window={int(d.get('map_window', 5))}"]
                op_used += 1
            else:
                toks += ["MAP", mp]
                op_used += 1

    inj = d["inject_impl"]
    if inj == "inject:topk":
        toks += ["INJECT", "inject:topk", f"k={int(d.get('inject_k', 5))}"]
    else:
        toks += ["INJECT", "inject:budget", f"budget={int(d.get('inject_budget', 8192))}"]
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
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn: Callable[[dict | None, str], dict] | None = None,
    run_agent_fn: Callable[[dict | None, str, dict], dict] | None = None,
) -> dict:
    t0 = time.monotonic()
    from coat.config import configure_cpu_threads

    configure_cpu_threads()
    space = PC.SpaceV2()
    cache = MaterializationCache() if use_reuse else None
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
            cache,
            use_reuse=use_reuse,
            use_early_pruning=(
                use_early_pruning and len(observations) >= 3 and ch != "init"
            ),
            mini_batch_frac=mini_batch_frac if ch != "init" else 1.0,
            concurrent_episodes=concurrent_episodes,
            channel=ch,
            early_pruning_min_frac=0.5,
            prepare_context_fn=prepare_context_fn,
            run_agent_fn=run_agent_fn,
        )
        observations.append(obs)
        all_receipts[k] = recs
        measured.add(k)
        cum_tok += sum(
            float(r.get("retrieval_tokens", 0.0))
            if r.get("reused")
            else float(r["tokens"])
            for r in recs.values()
        )
        nhv_curve.append(
            {
                "eval": len(observations),
                "cum_exec_tokens_m": round(cum_tok / 1e6, 4),
                "nhv": 0.0,
            }
        )

    if init_configs:
        seeds = list(init_configs)
    else:
        n_init_default = min(10, budget)
        seeds = [PC.config_of(L.SEEDS[n]) for n in ("A", "B", "C")][:n_init_default]
        if len(seeds) < n_init_default:
            extra = space.sample(
                n_init_default - len(seeds),
                seed=seed,
                avoid={PC.key_v2(s) for s in seeds},
                stratified=True,
            )
            seeds.extend(extra)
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

    bounds = nhv_bounds if nhv_bounds is not None else compute_nhv_bounds([observations])
    nhv_curve = recompute_nhv_curve(observations, nhv_curve, bounds)
    return {
        "method": method,
        "observations": observations,
        "receipts": all_receipts,
        "nhv_curve": nhv_curve,
        "final_nhv": round(normalized_hv(observations, bounds=bounds), 4),
        "cum_exec_tokens_m": round(cum_tok / 1e6, 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def _sobol_point_to_plan(u: np.ndarray) -> dict:
    """Map a scrambled Sobol point in [0, 1]^36 to a canonical valid plan
    spanning 1-branch and 2-branch topologies, operator orderings, and all COAT operators.
    """

    def _pick(val: float, choices: Sequence):
        idx = min(int(val * len(choices)), len(choices) - 1)
        return choices[idx]

    d = {
        "n_branches": _pick(u[0], [1, 1, 2]),
        "b1_subgoals": _pick(u[1], ["none", "none", "subgoals"]),
        "b1_vec": _pick(u[2], ["vector:hnsw", "vector:ivf"]),
        "b1_col": _pick(u[3], ["task", "step"]),
        "b1_n": _pick(u[4], [4, 8, 16, 32, 64, 128]),
        "b1_vthr": _pick(u[5], [0.0, 0.5, 0.6, 0.7]),
        "b1_graph_pos": _pick(u[6], ["before_fk", "after_fk"]),
        "graph_impl": _pick(
            u[7], ["none", "graph:bfs", "graph:best_first", "graph:beam"]
        ),
        "graph_depth": _pick(u[8], [1, 2, 3, 4, 5, 6]),
        "graph_fanout": _pick(u[9], [1, 2, 3, 4, 5, 6]),
        "graph_dir": _pick(u[10], ["forward", "backward", "both"]),
        "graph_width": _pick(u[11], [1, 2, 4, 8]),
        "filt_out": _pick(u[12], ["none", "success", "failure"]),
        "filt_ms": _pick(u[13], ["none", "10", "20", "40"]),
        "filt_llm": _pick(u[14], ["none", "none", "0.4", "0.6", "0.8"]),
        "rerank_impl": _pick(
            u[15],
            ["none", "rerank:utility", "rerank:colbert", "rerank:cross", "rerank:llm"],
        ),
        "post_order": _pick(u[16], ["filter_first", "rerank_first"]),
        "llm_cover": _pick(u[17], LLM_COVER_VALUES),
        "llm_view": _pick(u[18], LLM_VIEW_VALUES),
        "map_impl": _pick(
            u[19],
            [
                "none",
                "map:compact",
                "map:drop_thought",
                "map:action_obs",
                "map:actions",
                "map:step_window",
                "map:extract",
                "map:summary",
                "map:first_div",
            ],
        ),
        "map_window": _pick(u[20], [3, 5, 8]),
        "inject_impl": _pick(u[21], ["inject:topk", "inject:budget"]),
        "inject_k": _pick(u[22], [3, 5, 8, 10]),
        "inject_budget": _pick(u[23], [4096, 8192, 16384, 32768]),
        "b2_subgoals": _pick(u[24], ["none", "none", "subgoals"]),
        "b2_vec": _pick(u[25], ["vector:hnsw", "vector:ivf"]),
        "b2_col": _pick(u[26], ["task", "step"]),
        "b2_n": _pick(u[27], [4, 8, 16, 32, 64, 128]),
        "b2_vthr": _pick(u[28], [0.0, 0.5, 0.6, 0.7]),
        "b2_graph_pos": _pick(u[29], ["before_fk", "after_fk"]),
        "b2_graph_impl": _pick(
            u[30], ["none", "graph:bfs", "graph:best_first", "graph:beam"]
        ),
        "b2_graph_depth": _pick(u[31], [1, 2, 3, 4, 5, 6]),
        "b2_graph_fanout": _pick(u[32], [1, 2, 3, 4, 5, 6]),
        "b2_graph_dir": _pick(u[33], ["forward", "backward", "both"]),
        "b2_filt_out": _pick(u[34], ["none", "success", "failure"]),
        "merge_join": _pick(
            u[35], ["join:key_session", "join:key_pair", "join:llm"]
        ),
    }
    return _plan_from_discrete_dict(d)


def run_sobol_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    space = PC.SpaceV2()
    qmc = Sobol(d=36, scramble=True, seed=seed)
    m = max(6, math.ceil(math.log2(max(budget * 8, 64))))
    sobol_pts = qmc.random_base2(m=min(m, 10))
    cursor = [0]

    def _propose(obs, measured, rnd):
        while cursor[0] < len(sobol_pts):
            u = sobol_pts[cursor[0]]
            cursor[0] += 1
            try:
                cand = _sobol_point_to_plan(u)
            except ValueError:
                continue
            if PC.key_v2(cand) not in measured:
                return cand
        return space.sample(1, seed=seed + rnd * 17, avoid=measured, stratified=True)[0]

    return _run_loop(
        "sobol",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
    )


def run_motpe_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    study = optuna.create_study(
        directions=["maximize", "minimize", "minimize"], sampler=sampler
    )
    space = PC.SpaceV2()

    def _sample_trial(trial: optuna.Trial) -> dict:
        d: dict = {
            "n_branches": trial.suggest_categorical("n_branches", [1, 2]),
            "b1_subgoals": trial.suggest_categorical(
                "b1_subgoals", ["none", "subgoals"]
            ),
            "b1_vec": trial.suggest_categorical(
                "b1_vec", ["vector:hnsw", "vector:ivf"]
            ),
            "b1_col": trial.suggest_categorical("b1_col", ["task", "step"]),
            "b1_n": trial.suggest_categorical("b1_n", [4, 8, 16, 32, 64, 128]),
            "b1_vthr": trial.suggest_categorical("b1_vthr", [0.0, 0.5, 0.6, 0.7]),
            "b1_graph_pos": trial.suggest_categorical(
                "b1_graph_pos", ["before_fk", "after_fk"]
            ),
            "post_order": trial.suggest_categorical(
                "post_order", ["filter_first", "rerank_first"]
            ),
            "graph_impl": trial.suggest_categorical(
                "graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
            ),
            "filt_out": trial.suggest_categorical(
                "filt_out", ["none", "success", "failure"]
            ),
            "filt_ms": trial.suggest_categorical("filt_ms", ["none", "10", "20", "40"]),
            "filt_llm": trial.suggest_categorical(
                "filt_llm", ["none", "0.4", "0.6", "0.8"]
            ),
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
                    "map:extract",
                    "map:summary",
                    "map:first_div",
                ],
            ),
            "inject_impl": trial.suggest_categorical(
                "inject_impl", ["inject:topk", "inject:budget"]
            ),
        }
        if d["n_branches"] == 2:
            d["b2_subgoals"] = trial.suggest_categorical(
                "b2_subgoals", ["none", "subgoals"]
            )
            d["b2_vec"] = trial.suggest_categorical(
                "b2_vec", ["vector:hnsw", "vector:ivf"]
            )
            d["b2_col"] = trial.suggest_categorical("b2_col", ["task", "step"])
            d["b2_n"] = trial.suggest_categorical("b2_n", [4, 8, 16, 32, 64, 128])
            d["b2_vthr"] = trial.suggest_categorical("b2_vthr", [0.0, 0.5, 0.6, 0.7])
            d["b2_graph_pos"] = trial.suggest_categorical(
                "b2_graph_pos", ["before_fk", "after_fk"]
            )
            d["b2_graph_impl"] = trial.suggest_categorical(
                "b2_graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
            )
            if d["b2_graph_impl"] != "none":
                d["b2_graph_depth"] = trial.suggest_categorical(
                    "b2_graph_depth", [1, 2, 3, 4, 5, 6]
                )
                d["b2_graph_fanout"] = trial.suggest_categorical(
                    "b2_graph_fanout", [1, 2, 3, 4, 5, 6]
                )
                d["b2_graph_dir"] = trial.suggest_categorical(
                    "b2_graph_dir", ["forward", "backward", "both"]
                )
                if d["b2_graph_impl"] == "graph:beam":
                    d["b2_graph_width"] = trial.suggest_categorical(
                        "b2_graph_width", [1, 2, 4, 8]
                    )
            d["b2_filt_out"] = trial.suggest_categorical(
                "b2_filt_out", ["none", "success", "failure"]
            )
            d["b2_filt_ms"] = trial.suggest_categorical(
                "b2_filt_ms", ["none", "10", "20", "40"]
            )
            d["merge_join"] = trial.suggest_categorical(
                "merge_join", ["join:key_session", "join:key_pair", "join:llm"]
            )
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
        needs_llm = (
            d["rerank_impl"] == "rerank:llm"
            or d["filt_llm"] != "none"
            or d["map_impl"] in ("map:extract", "map:summary", "map:first_div")
            or d.get("merge_join") == "join:llm"
        )
        if needs_llm:
            d["llm_cover"] = trial.suggest_categorical("llm_cover", LLM_COVER_VALUES)
            d["llm_view"] = trial.suggest_categorical("llm_view", LLM_VIEW_VALUES)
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
    warm_started = [False]

    def _warm_start_optuna(obs: list[Observation]) -> None:
        from optuna.distributions import CategoricalDistribution

        dists = {
            "n_branches": CategoricalDistribution([1, 2]),
            "b1_subgoals": CategoricalDistribution(["none", "subgoals"]),
            "b1_vec": CategoricalDistribution(["vector:hnsw", "vector:ivf"]),
            "b1_col": CategoricalDistribution(["task", "step"]),
            "b1_n": CategoricalDistribution([4, 8, 16, 32, 64, 128]),
            "b1_vthr": CategoricalDistribution([0.0, 0.5, 0.6, 0.7]),
            "b1_graph_pos": CategoricalDistribution(["before_fk", "after_fk"]),
            "post_order": CategoricalDistribution(["filter_first", "rerank_first"]),
            "graph_impl": CategoricalDistribution(
                ["none", "graph:bfs", "graph:best_first", "graph:beam"]
            ),
            "graph_depth": CategoricalDistribution([1, 2, 3, 4, 5, 6]),
            "graph_fanout": CategoricalDistribution([1, 2, 3, 4, 5, 6]),
            "graph_dir": CategoricalDistribution(["forward", "backward", "both"]),
            "graph_width": CategoricalDistribution([1, 2, 4, 8]),
            "filt_out": CategoricalDistribution(["none", "success", "failure"]),
            "filt_ms": CategoricalDistribution(["none", "10", "20", "40"]),
            "filt_llm": CategoricalDistribution(["none", "0.4", "0.6", "0.8"]),
            "rerank_impl": CategoricalDistribution(
                [
                    "none",
                    "rerank:utility",
                    "rerank:colbert",
                    "rerank:cross",
                    "rerank:llm",
                ]
            ),
            "map_impl": CategoricalDistribution(
                [
                    "none",
                    "map:compact",
                    "map:drop_thought",
                    "map:action_obs",
                    "map:actions",
                    "map:step_window",
                    "map:extract",
                    "map:summary",
                    "map:first_div",
                ]
            ),
            "map_window": CategoricalDistribution([3, 5, 8]),
            "llm_cover": CategoricalDistribution(LLM_COVER_VALUES),
            "llm_view": CategoricalDistribution(LLM_VIEW_VALUES),
            "inject_impl": CategoricalDistribution(["inject:topk", "inject:budget"]),
            "inject_k": CategoricalDistribution([3, 5, 8, 10]),
            "inject_budget": CategoricalDistribution([4096, 8192, 16384, 32768]),
            "b2_subgoals": CategoricalDistribution(["none", "subgoals"]),
            "b2_vec": CategoricalDistribution(["vector:hnsw", "vector:ivf"]),
            "b2_col": CategoricalDistribution(["task", "step"]),
            "b2_n": CategoricalDistribution([4, 8, 16, 32, 64, 128]),
            "b2_vthr": CategoricalDistribution([0.0, 0.5, 0.6, 0.7]),
            "b2_graph_pos": CategoricalDistribution(["before_fk", "after_fk"]),
            "b2_graph_impl": CategoricalDistribution(
                ["none", "graph:bfs", "graph:best_first", "graph:beam"]
            ),
            "b2_graph_depth": CategoricalDistribution([1, 2, 3, 4, 5, 6]),
            "b2_graph_fanout": CategoricalDistribution([1, 2, 3, 4, 5, 6]),
            "b2_graph_dir": CategoricalDistribution(["forward", "backward", "both"]),
            "b2_graph_width": CategoricalDistribution([1, 2, 4, 8]),
            "b2_filt_out": CategoricalDistribution(["none", "success", "failure"]),
            "b2_filt_ms": CategoricalDistribution(["none", "10", "20", "40"]),
            "merge_join": CategoricalDistribution(
                ["join:key_session", "join:key_pair", "join:llm"]
            ),
        }
        for o in obs:
            if not o.complete:
                continue
            d = _discrete_dict_from_plan(o.config)
            if not d:
                continue
            params = {k: v for k, v in d.items() if k in dists and v in dists[k].choices}
            used_dists = {k: dists[k] for k in params}
            try:
                study.add_trial(
                    optuna.trial.create_trial(
                        params=params,
                        distributions=used_dists,
                        values=[float(o.q), float(o.t), float(o.l)],
                    )
                )
            except Exception:
                continue

    def _propose(obs, measured, rnd):
        if not warm_started[0]:
            _warm_start_optuna(obs)
            warm_started[0] = True
        elif (rnd - 1) in pending and obs:
            last = obs[-1]
            tr_prev = pending.pop(rnd - 1)
            if last.complete:
                study.tell(tr_prev, [last.q, last.t, last.l])
            else:
                study.tell(tr_prev, state=optuna.trial.TrialState.PRUNED)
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
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
    )


def run_smac3_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    allow_rf_fallback: bool = False,
    prepare_context_fn=None,
    run_agent_fn=None,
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
        if not allow_rf_fallback:
            raise ImportError(
                "SMAC3 (`smac` and `ConfigSpace`) is required for full-mode SMAC3 baseline. "
                "Install `requirements-baselines.txt` into the active environment."
            )
        from sklearn.ensemble import RandomForestRegressor

        def _rf_parego(obs, measured, rnd):
            comp = [o for o in obs if o.complete] or obs
            x_tr = np.array([fcodec.encode(o.config) for o in comp], dtype=float)
            obj = ObjectiveSpec.from_observations(comp)
            y_tr, _ = obj.tensors(comp)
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

        res = _run_loop(
            "smac3",
            task_ids,
            eval_task_fn,
            _rf_parego,
            budget=budget,
            seed=seed,
            init_configs=init_configs,
            nhv_bounds=nhv_bounds,
            use_reuse=use_reuse,
            use_early_pruning=use_early_pruning,
            mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
            prepare_context_fn=prepare_context_fn,
            run_agent_fn=run_agent_fn,
        )
        res["backend"] = "sklearn_rf_smoke_fallback"
        return res

    cs = ConfigurationSpace(seed=seed)
    n_branches = Categorical("n_branches", [1, 2])
    b1_subgoals = Categorical("b1_subgoals", ["none", "subgoals"])
    b1_vec = Categorical("b1_vec", ["vector:hnsw", "vector:ivf"])
    b1_col = Categorical("b1_col", ["task", "step"])
    b1_n = OrdinalHyperparameter("b1_n", sequence=[4, 8, 16, 32, 64, 128])
    b1_vthr = OrdinalHyperparameter("b1_vthr", sequence=[0.0, 0.5, 0.6, 0.7])
    b1_graph_pos = Categorical("b1_graph_pos", ["before_fk", "after_fk"])
    post_order = Categorical("post_order", ["filter_first", "rerank_first"])
    b2_subgoals = Categorical("b2_subgoals", ["none", "subgoals"])
    b2_vec = Categorical("b2_vec", ["vector:hnsw", "vector:ivf"])
    b2_col = Categorical("b2_col", ["task", "step"])
    b2_n = OrdinalHyperparameter("b2_n", sequence=[4, 8, 16, 32, 64, 128])
    b2_vthr = OrdinalHyperparameter("b2_vthr", sequence=[0.0, 0.5, 0.6, 0.7])
    b2_graph_pos = Categorical("b2_graph_pos", ["before_fk", "after_fk"])
    b2_graph_impl = Categorical(
        "b2_graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
    )
    b2_graph_depth = OrdinalHyperparameter("b2_graph_depth", sequence=[1, 2, 3, 4, 5, 6])
    b2_graph_fanout = OrdinalHyperparameter("b2_graph_fanout", sequence=[1, 2, 3, 4, 5, 6])
    b2_graph_dir = Categorical("b2_graph_dir", ["forward", "backward", "both"])
    b2_graph_width = OrdinalHyperparameter("b2_graph_width", sequence=[1, 2, 4, 8])
    b2_filt_out = Categorical("b2_filt_out", ["none", "success", "failure"])
    b2_filt_ms = Categorical("b2_filt_ms", ["none", "10", "20", "40"])
    merge_join = Categorical("merge_join", ["join:key_session", "join:key_pair", "join:llm"])
    graph_impl = Categorical(
        "graph_impl", ["none", "graph:bfs", "graph:best_first", "graph:beam"]
    )
    graph_depth = OrdinalHyperparameter("graph_depth", sequence=[1, 2, 3, 4, 5, 6])
    graph_fanout = OrdinalHyperparameter("graph_fanout", sequence=[1, 2, 3, 4, 5, 6])
    graph_dir = Categorical("graph_dir", ["forward", "backward", "both"])
    graph_width = OrdinalHyperparameter("graph_width", sequence=[1, 2, 4, 8])
    filt_out = Categorical("filt_out", ["none", "success", "failure"])
    filt_ms = Categorical("filt_ms", ["none", "10", "20", "40"])
    filt_llm = Categorical("filt_llm", ["none", "0.4", "0.6", "0.8"])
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
            "map:extract",
            "map:summary",
            "map:first_div",
        ],
    )
    map_window = OrdinalHyperparameter("map_window", sequence=[3, 5, 8])
    llm_cover = OrdinalHyperparameter("llm_cover", sequence=LLM_COVER_VALUES)
    llm_view = Categorical("llm_view", LLM_VIEW_VALUES)
    inject_impl = Categorical("inject_impl", ["inject:topk", "inject:budget"])
    inject_k = OrdinalHyperparameter("inject_k", sequence=[3, 5, 8, 10])
    inject_budget = OrdinalHyperparameter(
        "inject_budget", sequence=[4096, 8192, 16384, 32768]
    )
    cs.add(
        [
            n_branches,
            b1_subgoals,
            b1_vec,
            b1_col,
            b1_n,
            b1_vthr,
            b1_graph_pos,
            post_order,
            b2_subgoals,
            b2_vec,
            b2_col,
            b2_n,
            b2_vthr,
            b2_graph_pos,
            b2_graph_impl,
            b2_graph_depth,
            b2_graph_fanout,
            b2_graph_dir,
            b2_graph_width,
            b2_filt_out,
            b2_filt_ms,
            merge_join,
            graph_impl,
            graph_depth,
            graph_fanout,
            graph_dir,
            graph_width,
            filt_out,
            filt_ms,
            filt_llm,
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
            InCondition(b2_subgoals, n_branches, [2]),
            InCondition(b2_vec, n_branches, [2]),
            InCondition(b2_col, n_branches, [2]),
            InCondition(b2_n, n_branches, [2]),
            InCondition(b2_vthr, n_branches, [2]),
            InCondition(b2_graph_pos, n_branches, [2]),
            InCondition(b2_graph_impl, n_branches, [2]),
            InCondition(
                b2_graph_depth,
                b2_graph_impl,
                ["graph:bfs", "graph:best_first", "graph:beam"],
            ),
            InCondition(
                b2_graph_fanout,
                b2_graph_impl,
                ["graph:bfs", "graph:best_first", "graph:beam"],
            ),
            InCondition(
                b2_graph_dir,
                b2_graph_impl,
                ["graph:bfs", "graph:best_first", "graph:beam"],
            ),
            InCondition(b2_graph_width, b2_graph_impl, ["graph:beam"]),
            InCondition(b2_filt_out, n_branches, [2]),
            InCondition(b2_filt_ms, n_branches, [2]),
            InCondition(merge_join, n_branches, [2]),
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
            InCondition(inject_k, inject_impl, ["inject:topk"]),
            InCondition(inject_budget, inject_impl, ["inject:budget"]),
        ]
    )

    tmpdir = tempfile.TemporaryDirectory()
    scenario = Scenario(
        cs,
        objectives=["neg_q", "ln_t", "ln_l"],
        n_trials=budget,
        seed=seed,
        output_directory=tmpdir.name,
        deterministic=True,
    )
    init_design = HPO.get_initial_design(scenario, n_configs=0)
    smac = HPO(
        scenario,
        lambda c, seed=0: {"neg_q": 0.0, "ln_t": 0.0, "ln_l": 0.0},
        initial_design=init_design,
        multi_objective_algorithm=ParEGO(scenario),
        overwrite=True,
    )
    last_info: list[TrialInfo] = []
    smac_warm_started = [False]

    def _warm_start_smac(obs: list[Observation]) -> None:
        from ConfigSpace import Configuration

        # Resolve active hyperparameters cleanly against ConfigSpace conditions
        for o in obs:
            if not o.complete:
                continue
            d = _discrete_dict_from_plan(o.config)
            if not d:
                continue
            raw_vals = {}
            for hp in list(cs.values()):
                if hp.name in d:
                    raw_vals[hp.name] = d[hp.name]
            # Drop conditionally inactive parameters so ConfigSpace validates strictly
            active_vals = dict(raw_vals)
            if active_vals.get("n_branches", 1) != 2:
                for k in list(active_vals):
                    if k.startswith("b2_") or k == "merge_join":
                        active_vals.pop(k, None)
            if active_vals.get("graph_impl", "none") == "none":
                for k in ("graph_depth", "graph_fanout", "graph_dir", "graph_width"):
                    active_vals.pop(k, None)
            elif active_vals.get("graph_impl") != "graph:beam":
                active_vals.pop("graph_width", None)
            if active_vals.get("b2_graph_impl", "none") == "none":
                for k in ("b2_graph_depth", "b2_graph_fanout", "b2_graph_dir", "b2_graph_width"):
                    active_vals.pop(k, None)
            elif active_vals.get("b2_graph_impl") != "graph:beam":
                active_vals.pop("b2_graph_width", None)
            if active_vals.get("map_impl") != "map:step_window":
                active_vals.pop("map_window", None)
            if active_vals.get("inject_impl") == "inject:topk":
                active_vals.pop("inject_budget", None)
            else:
                active_vals.pop("inject_k", None)
            cfg_obj = Configuration(cs, values=active_vals)
            smac.tell(
                TrialInfo(config=cfg_obj, seed=seed),
                TrialValue(
                    cost=[-o.q, math.log(max(o.t, 1.0)), math.log(max(o.l, 1e-3))]
                ),
            )

    def _smac_propose(obs, measured, rnd):
        from smac.runhistory.enumerations import StatusType

        if not smac_warm_started[0]:
            _warm_start_smac(obs)
            smac_warm_started[0] = True
        elif last_info and obs:
            prev = last_info.pop()
            o = obs[-1]
            # Feed completed observations to SMAC3 surrogate; mark early-pruned runs as crashed
            if o.complete:
                smac.tell(
                    prev,
                    TrialValue(
                        cost=[-o.q, math.log(max(o.t, 1.0)), math.log(max(o.l, 1e-3))]
                    ),
                )
            else:
                smac.tell(prev, TrialValue(cost=[1.0, 20.0, 10.0], status=StatusType.CRASHED))
        for _ in range(16):
            info = smac.ask()
            d = {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in dict(info.config).items()
            }
            try:
                cand = _plan_from_discrete_dict(d)
            except ValueError:
                smac.tell(info, TrialValue(cost=[1.0, 20.0, 10.0], status=StatusType.CRASHED))
                continue
            if PC.key_v2(cand) not in measured:
                last_info.append(info)
                return cand
            smac.tell(info, TrialValue(cost=[1.0, 20.0, 10.0], status=StatusType.CRASHED))
        return space.sample(1, seed=seed + rnd * 41, avoid=measured)[0]

    try:
        res = _run_loop(
            "smac3",
            task_ids,
            eval_task_fn,
            _smac_propose,
            budget=budget,
            seed=seed,
            init_configs=init_configs,
            nhv_bounds=nhv_bounds,
            use_reuse=use_reuse,
            use_early_pruning=use_early_pruning,
            mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
            prepare_context_fn=prepare_context_fn,
            run_agent_fn=run_agent_fn,
        )
        res["backend"] = "smac3"
        return res
    finally:
        tmpdir.cleanup()


def run_discrete_gp_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    acquisition: str = "qlognparego",
    budget: int = 50,
    pool_size: int = 1024,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    """Discrete GP baseline (Paper Table 4 & Section 7.1): noise-aware Matern-5/2 GP
    over discrete plan vectors paired with qLogNParEGO or qLogNEHVI.
    """
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        comp = [o for o in obs if o.complete] or obs
        obj = ObjectiveSpec.from_observations(comp)
        gp = fit_discrete_matern_gp(fcodec, comp, obj, seed=seed + rnd, maxiter=100)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in comp], dtype=torch.double
        )
        pool = space.sample(pool_size, seed=seed + rnd * 23, avoid=measured)
        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        if acquisition == "qlognparego":
            scores = score_qlognparego(
                gp, x_base, x_cand, seed=seed + rnd, mc_samples=32
            )
        else:
            scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=32)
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
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
    )


def run_rag_pe_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    budget: int = 50,
    pool_size: int = 1024,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    """RAG-PE baseline (Paper Table 4 & Section 7.1): noise-aware discrete Matern-5/2 GPs
    with qLogNEHVI over stage-guided proposals, discrete refinements, and crossovers
    without a continuous latent space.
    """
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        comp = [o for o in obs if o.complete] or obs
        obj = ObjectiveSpec.from_observations(comp)
        gp = fit_discrete_matern_gp(fcodec, comp, obj, seed=seed + rnd, maxiter=100)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in comp], dtype=torch.double
        )
        q = np.array([o.q for o in comp], dtype=float)
        t = np.array([o.t for o in comp], dtype=float)
        l = np.array([o.l for o in comp], dtype=float)
        front_idx = strict_front_3d(q, t, l)
        parents = [comp[i].config for i in front_idx] or [comp[0].config]

        n_stage = max(8, pool_size // 2)
        n_refine = max(4, pool_size // 4)
        n_cross = max(4, pool_size - n_stage - n_refine)

        pool: list[dict] = []
        seen = set(measured)

        def _add(cfgs: Sequence[dict]) -> None:
            for c in cfgs:
                k = PC.key_v2(c)
                if k not in seen:
                    seen.add(k)
                    pool.append(c)

        # 1. Stage-guided proposals (stratified over plan depth & branch topologies)
        _add(
            space.sample(
                n_stage, seed=seed + rnd * 23, avoid=seen, stratified=True
            )
        )
        # 2. Discrete refinements around Pareto-frontier plans
        rng = random.Random(seed + rnd * 41)
        for j in range(n_refine):
            parent = parents[j % len(parents)]
            mut = space.mutate(
                parent,
                n_edits=rng.randint(1, 2),
                seed=seed + rnd * 1009 + j,
            )
            _add([mut])
        # 3. Crossovers among top/frontier plans
        if len(parents) >= 2:
            _add(
                space.recombine(
                    parents, seed=seed + rnd * 67, count=n_cross
                )
            )
        if not pool:
            pool = space.sample(max(8, pool_size // 4), seed=seed + rnd * 97, avoid=measured)

        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=32)
        return pool[int(np.argmax(scores))]

    return _run_loop(
        "rag_pe",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
    )


def run_wo_vae_discrete_baseline(
    task_ids: Sequence[str],
    eval_task_fn,
    *,
    dataset: str = "scienceworld",
    budget: int = 50,
    n_proposals: int = 1000,
    seed: int = 0,
    init_configs: Sequence[dict] = (),
    url: str = "",
    api_key: str = "",
    model: str = "Qwen/Qwen3.8-27B",
    offline_proposer: bool = False,
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    """w/o VAE discrete local mutation ablation: removes the VAE encoder, decoder,
    and pCN walks while keeping Structure GP + qLogNEHVI and the LLM Proposer intact.
    """
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        comp = [o for o in obs if o.complete] or obs
        obj = ObjectiveSpec.from_observations(comp)
        gp = fit_structure_gp(fcodec, comp, obj, seed=seed + rnd, maxiter=100)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in comp], dtype=torch.double
        )
        q = np.array([o.q for o in comp], dtype=float)
        t = np.array([o.t for o in comp], dtype=float)
        l = np.array([o.l for o in comp], dtype=float)
        front_idx = strict_front_3d(q, t, l)
        parents = [comp[i].config for i in front_idx] + [o.config for o in comp[:4]]
        rng = random.Random(seed + rnd * 89)
        pool: list[dict] = []
        seen = set(measured)
        rep = propose_with_llm(
            comp,
            obj,
            round_index=rnd,
            dataset=dataset,
            url=url,
            api_key=api_key,
            model=model,
            max_proposals=8,
            offline_fallback=offline_proposer,
            seed=seed + rnd * 31,
        )
        for cand in rep.proposals:
            k = PC.key_v2(cand)
            if k not in seen:
                seen.add(k)
                pool.append(cand)
        for j in range(n_proposals):
            parent = parents[j % len(parents)]
            cand = space.mutate(
                parent,
                n_edits=rng.randint(1, 4),
                seed=seed + rnd * 4099 + j,
            )
            k = PC.key_v2(cand)
            if k not in seen:
                seen.add(k)
                pool.append(cand)
        if len(pool) < max(8, n_proposals // 10):
            pool.extend(
                space.sample(
                    max(8, n_proposals // 10),
                    seed=seed + rnd * 173,
                    avoid=seen,
                )
            )
        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=32)
        return pool[int(np.argmax(scores))]

    return _run_loop(
        "wo_vae_discrete",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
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
    offline_proposer: bool = False,
    nhv_bounds: NHVBounds | None = None,
    use_reuse: bool = True,
    use_early_pruning: bool = True,
    mini_batch_frac: float = 0.05,
    concurrent_episodes: int = 1,
    prepare_context_fn=None,
    run_agent_fn=None,
) -> dict:
    space = PC.SpaceV2()
    fcodec = FeatureCodec(space, PC.plan_of)

    def _propose(obs, measured, rnd):
        comp = [o for o in obs if o.complete] or obs
        obj = ObjectiveSpec.from_observations(comp)
        gp = fit_structure_gp(fcodec, comp, obj, seed=seed + rnd, maxiter=100)
        x_base = torch.tensor(
            [fcodec.encode(o.config) for o in comp], dtype=torch.double
        )
        rep = propose_with_llm(
            comp,
            obj,
            round_index=rnd,
            dataset=dataset,
            url=url,
            api_key=api_key,
            model=model,
            max_proposals=8,
            offline_fallback=offline_proposer,
            seed=seed + rnd * 47,
        )
        pool = [c for c in rep.proposals if PC.key_v2(c) not in measured]
        if not pool:
            pool = space.sample(8, seed=seed + rnd * 59, avoid=measured)
        x_cand = torch.tensor([fcodec.encode(c) for c in pool], dtype=torch.double)
        scores = score_qlognehvi(gp, x_base, x_cand, seed=seed + rnd, mc_samples=32)
        return pool[int(np.argmax(scores))]

    return _run_loop(
        "llm_decoder",
        task_ids,
        eval_task_fn,
        _propose,
        budget=budget,
        seed=seed,
        init_configs=init_configs,
        nhv_bounds=nhv_bounds,
        use_reuse=use_reuse,
        use_early_pruning=use_early_pruning,
        mini_batch_frac=mini_batch_frac,
        concurrent_episodes=concurrent_episodes,
        prepare_context_fn=prepare_context_fn,
        run_agent_fn=run_agent_fn,
    )
