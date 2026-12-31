from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from coat.grammar import lang as L
from coat.grammar import sampler as S
from coat.vae.model import PlanVAE, decode_masked, load_checkpoint, to_matrix

PLAN_FIELD = "plan_v2"
GRAMMAR_ID = "coat-plan-grammar-v2"
ENCODE_BATCH = 4096


def digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Affine:
    lo: tuple[float, ...]
    hi: tuple[float, ...]

    def to_u(self, z: torch.Tensor) -> torch.Tensor:
        lo = torch.tensor(self.lo, dtype=z.dtype, device=z.device)
        hi = torch.tensor(self.hi, dtype=z.dtype, device=z.device)
        return (z - lo) / (hi - lo).clamp_min(1e-8)

    def to_z(self, u: torch.Tensor) -> torch.Tensor:
        lo = torch.tensor(self.lo, dtype=u.dtype, device=u.device)
        hi = torch.tensor(self.hi, dtype=u.dtype, device=u.device)
        return lo + u * (hi - lo)


def affine_from_z(z_train: np.ndarray, z_init: np.ndarray | None = None) -> Affine:
    pts = (
        z_train if z_init is None or len(z_init) == 0 else np.vstack([z_train, z_init])
    )
    mu = z_train.mean(axis=0)
    sd = np.maximum(z_train.std(axis=0), 1e-3)
    lo = np.minimum(mu - 4.0 * sd, pts.min(axis=0))
    hi = np.maximum(mu + 4.0 * sd, pts.max(axis=0))
    span = np.maximum(hi - lo, 1e-3)
    lo = lo - 0.05 * span
    hi = hi + 0.05 * span
    return Affine(tuple(float(v) for v in lo), tuple(float(v) for v in hi))


def plan_string(plan: L.Plan) -> str:
    return " ".join(L.tokens_of(plan))


def config_of(plan: L.Plan) -> dict:
    return {PLAN_FIELD: plan_string(plan)}


@lru_cache(maxsize=200_000)
def _canonical_string(s: str) -> str:
    toks = s.split()
    if not toks or toks[-1] != L.EOS:
        raise ValueError("plan string must end with <eos>")
    return plan_string(L.canonicalize(L.parse(toks)))


def canonical_config(config) -> dict:
    if (
        not isinstance(config, Mapping)
        or set(config) != {PLAN_FIELD}
        or not isinstance(config[PLAN_FIELD], str)
    ):
        raise TypeError(f"a plan configuration must be {{{PLAN_FIELD!r}: str}}")
    return {PLAN_FIELD: _canonical_string(config[PLAN_FIELD])}


def plan_of(config) -> L.Plan:
    return L.parse(canonical_config(config)[PLAN_FIELD].split())


@lru_cache(maxsize=200_000)
def _key_of_string(s: str) -> str:
    return hashlib.sha256(_canonical_string(s).encode()).hexdigest()


def key_v2(config) -> str:
    canonical_config(config)
    return _key_of_string(config[PLAN_FIELD])


def describe(config) -> str:
    return canonical_config(config)[PLAN_FIELD].removesuffix(" " + L.EOS)


def stats(config) -> dict:
    p = plan_of(config)
    ops = [g for g in p if g.op in L.OPS]
    return {
        "ops": len(ops),
        "branches": sum(g.op == L.Q for g in p),
        "llm": sum(L.IMPL[g.impl].llm for g in ops),
        "impls": [g.impl for g in p if g.impl],
        "inject": p[-1].impl,
        "params": {n: v for g in p for n, v in g.params},
    }


class _Plan:
    def __init__(self, config):
        self.config = config

    def describe(self) -> str:
        return describe(self.config)


def _stack_types(plan: L.Plan) -> list[tuple]:
    m, out = L.Machine(), []
    for g in plan:
        for t in g.tokens():
            m.feed(t)
        out.append(tuple(c.typ for c in m.state.stack))
    return out


class SpaceV2:
    identity = digest(
        [
            GRAMMAR_ID,
            list(L.VOCAB),
            L.MAX_LEN,
            L.MAX_OPS,
            L.MAX_Q,
            L.MAX_LLM,
            sorted(L.CHAIN_CAP.items()),
        ]
    )
    domains = MappingProxyType({})

    @staticmethod
    def canonicalize(config) -> dict:
        return canonical_config(config)

    @staticmethod
    def key(config) -> str:
        return key_v2(config)

    @staticmethod
    def plan(config) -> _Plan:
        return _Plan(canonical_config(config))

    @staticmethod
    def default() -> dict:
        return config_of(L.SEEDS["A"])

    def sample(
        self,
        n: int,
        *,
        seed: int,
        avoid=(),
        max_draws: int | None = None,
        stratified: bool = False,
    ) -> list[dict]:
        if n <= 0:
            return []
        draws = max(512, 16 * n) if max_draws is None else max(int(max_draws), n)
        rng = random.Random(int(seed))
        blocked, seen = set(avoid), {}
        st = S.strata() if stratified else None
        for _ in range(draws):
            if st is not None:
                b, m = rng.choice(st)
                c = config_of(S.sample_one(rng, m, b))
            else:
                c = config_of(S.sample_random_valid(rng))
            k = key_v2(c)
            if k not in blocked:
                seen.setdefault(k, c)
            if len(seen) == n:
                break
        return list(seen.values())

    @staticmethod
    def recombine(parents: Sequence, *, seed: int = 0, count: int = 64) -> list[dict]:
        rng = random.Random(seed)
        plans = [plan_of(p) for p in parents]
        if len(plans) < 2:
            return []
        types = [_stack_types(p) for p in plans]
        seen: dict = {}
        for _ in range(count * 8):
            ia, ib = rng.sample(range(len(plans)), 2)
            a, b = plans[ia], plans[ib]
            if rng.random() < 0.5:
                cuts = [
                    (i, j)
                    for i in range(len(a) - 1)
                    for j in range(len(b) - 1)
                    if types[ia][i] == types[ib][j]
                ]
                if not cuts:
                    continue
                i, j = rng.choice(cuts)
                child = a[: i + 1] + b[j + 1 :]
            else:
                shared = sorted(
                    {g.impl for g in a if g.impl}
                    & {g.impl for g in b if g.impl and g.params}
                )
                if not shared:
                    continue
                pick = set(rng.sample(shared, min(len(shared), rng.choice((1, 2)))))
                donor = {}
                for g in b:
                    if g.impl in pick:
                        donor.setdefault(g.impl, g.params)
                child = tuple(
                    L.Group(g.op, g.impl, donor[g.impl]) if g.impl in donor else g
                    for g in a
                )
            try:
                c = canonical_config({PLAN_FIELD: plan_string(child)})
            except ValueError:
                continue
            seen.setdefault(key_v2(c), c)
            if len(seen) >= count:
                break
        return list(seen.values())

    @staticmethod
    def mutate(
        parent: Mapping,
        *,
        n_edits: int = 1,
        seed: int = 0,
    ) -> dict:
        """Apply n_edits (1..4) grammar-valid local edits to a query plan tree:
        parameter value changes, implementation swaps, operator insertions/deletions,
        adjacent operator reorders, and branch rewrites.
        """
        rng = random.Random(seed)
        cur = plan_of(parent)

        def _random_params(impl_name: str, in_typ: str) -> tuple:
            impl = L.IMPL[impl_name]
            if in_typ not in impl.sig:
                raise ValueError("incompatible type")
            _, pnames = impl.sig[in_typ]
            return tuple((pn, rng.choice(L.PARAMS[pn][0])) for pn in pnames)

        def _try_canon(groups: Sequence[L.Group]) -> L.Plan | None:
            try:
                cand = L.canonicalize(L.parse(L.tokens_of(tuple(groups))))
                return cand
            except ValueError:
                return None

        for _ in range(max(1, int(n_edits))):
            applied = False
            for _attempt in range(12):
                kind = rng.choice(
                    ("param", "swap_impl", "insert", "delete", "reorder", "branch")
                )
                groups = list(cur)
                cand_groups: list[L.Group] | None = None

                if kind == "param":
                    editable = [
                        i
                        for i, g in enumerate(groups)
                        if any(
                            len(L.PARAMS[pn][0]) > 1 for pn, _ in g.params
                        )
                    ]
                    if editable:
                        idx = rng.choice(editable)
                        g = groups[idx]
                        plist = list(g.params)
                        pidx = rng.choice(
                            [j for j, (pn, _) in enumerate(plist) if len(L.PARAMS[pn][0]) > 1]
                        )
                        pn, pv = plist[pidx]
                        choices = [v for v in L.PARAMS[pn][0] if v != pv]
                        plist[pidx] = (pn, rng.choice(choices))
                        groups[idx] = L.Group(g.op, g.impl, tuple(plist))
                        cand_groups = groups

                elif kind == "swap_impl":
                    stypes = _stack_types(cur)
                    swappable = [
                        i
                        for i, g in enumerate(groups)
                        if g.impl is not None and g.op != L.Q and i > 0
                    ]
                    if swappable:
                        idx = rng.choice(swappable)
                        g = groups[idx]
                        in_t = stypes[idx - 1][-1] if stypes[idx - 1] else "query"
                        alts = [
                            im
                            for im in L.IMPLS
                            if im.op == g.op
                            and im.name != g.impl
                            and im.arity == L.IMPL[g.impl].arity
                            and in_t in im.sig
                        ]
                        if alts:
                            im = rng.choice(alts)
                            groups[idx] = L.Group(
                                im.op, im.name, _random_params(im.name, in_t)
                            )
                            cand_groups = groups

                elif kind == "insert" and len(groups) < L.MAX_OPS + 3:
                    stypes = _stack_types(cur)
                    pos = rng.randint(1, max(1, len(groups) - 1))
                    in_t = stypes[pos - 1][-1] if stypes[pos - 1] else "query"
                    unary_impls = [
                        im
                        for im in L.IMPLS
                        if im.arity == 1
                        and im.op in ("FILTER", "RERANK", "MAP", "GRAPH")
                        and in_t in im.sig
                        and im.sig[in_t][0] == in_t
                    ]
                    if unary_impls:
                        im = rng.choice(unary_impls)
                        new_g = L.Group(im.op, im.name, _random_params(im.name, in_t))
                        cand_groups = groups[:pos] + [new_g] + groups[pos:]

                elif kind == "delete":
                    deletable = [
                        i
                        for i, g in enumerate(groups)
                        if g.op in ("FILTER", "RERANK", "MAP", "GRAPH")
                    ]
                    if deletable:
                        idx = rng.choice(deletable)
                        cand_groups = groups[:idx] + groups[idx + 1 :]

                elif kind == "reorder":
                    pairs = [
                        i
                        for i in range(1, len(groups) - 2)
                        if groups[i].op in ("FILTER", "RERANK", "MAP", "GRAPH")
                        and groups[i + 1].op in ("FILTER", "RERANK", "MAP", "GRAPH")
                        and groups[i].op != groups[i + 1].op
                    ]
                    if pairs:
                        idx = rng.choice(pairs)
                        groups[idx], groups[idx + 1] = groups[idx + 1], groups[idx]
                        cand_groups = groups

                elif kind == "branch":
                    other = S.sample_random_valid(rng)
                    recomb = SpaceV2.recombine(
                        [config_of(cur), config_of(other)],
                        seed=rng.randint(0, 10_000_000),
                        count=4,
                    )
                    if recomb:
                        cand_groups = list(plan_of(rng.choice(recomb)))

                if cand_groups is not None:
                    res = _try_canon(cand_groups)
                    if res is not None and res != cur:
                        cur = res
                        applied = True
                        break
            if not applied:
                break
        return config_of(cur)


@torch.no_grad()
def encode_matrix(
    model: PlanVAE, x: np.ndarray, batch: int = ENCODE_BATCH
) -> torch.Tensor:
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(np.asarray(x[i : i + batch], dtype=np.int64), device=dev)
        out.append(model.encode_mean(xb[:, 1:]).double().cpu())
    return torch.cat(out, 0) if out else torch.zeros((0, model.d), dtype=torch.double)


class CodecV2:
    def __init__(self, space: SpaceV2, model: PlanVAE, affine: Affine):
        model.eval()
        self.space = space
        self.model = model
        self.affine = affine
        self.d = model.d
        self._cache: dict[str, list[float]] = {}

    def key(self, config) -> str:
        return self.space.key(config)

    def encode_z(self, configs) -> torch.Tensor:
        configs = [canonical_config(c) for c in configs]
        if not configs:
            return torch.zeros((0, self.d), dtype=torch.double)
        return encode_matrix(self.model, to_matrix([plan_of(c) for c in configs]))

    def encode_many(self, configs) -> torch.Tensor:
        configs = [canonical_config(c) for c in configs]
        if not configs:
            return torch.zeros((0, self.d), dtype=torch.double)
        todo = list(
            {self.key(c): c for c in configs if self.key(c) not in self._cache}.values()
        )
        if todo:
            z = encode_matrix(self.model, to_matrix([plan_of(c) for c in todo]))
            for c, row in zip(todo, self.affine.to_u(z)):
                self._cache.setdefault(self.key(c), row.tolist())
        return torch.tensor(
            [self._cache[self.key(c)] for c in configs], dtype=torch.double
        )

    @torch.no_grad()
    def decode_z(self, z: torch.Tensor) -> list[dict]:
        z = torch.as_tensor(z, dtype=torch.double).reshape(-1, self.d)
        p = next(self.model.parameters())
        plans, _ = decode_masked(self.model, z.to(device=p.device, dtype=p.dtype))
        return [config_of(q) for q in plans]

    @torch.no_grad()
    def decode(self, u: torch.Tensor) -> list[dict]:
        u = torch.as_tensor(u, dtype=torch.double).reshape(-1, self.d)
        return self.decode_z(self.affine.to_z(u))


def load_codec(
    ckpt_path: str | Path,
    corpus_path: str | Path | None = None,
    init_configs: Sequence[Mapping] = (),
    device: str = "cpu",
) -> CodecV2:
    model, _ = load_checkpoint(ckpt_path, device=device)
    space = SpaceV2()
    if corpus_path is not None and Path(corpus_path).exists():
        with np.load(corpus_path) as data:
            x_tr = data["train"][: min(4096, len(data["train"]))]
        z_tr = encode_matrix(model, x_tr).numpy()
    else:
        sample_cfgs = space.sample(64, seed=0)
        z_tr = encode_matrix(
            model, to_matrix([plan_of(c) for c in sample_cfgs])
        ).numpy()
    z_init = (
        encode_matrix(model, to_matrix([plan_of(c) for c in init_configs])).numpy()
        if init_configs
        else None
    )
    aff = affine_from_z(z_tr, z_init)
    return CodecV2(space, model, aff)
