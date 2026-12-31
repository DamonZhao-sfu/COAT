from __future__ import annotations

import math
import random
from functools import lru_cache

from . import lang as L


def _combos(ch, in_type) -> int:
    return math.prod(
        len(L.PARAMS[n][0]) for n in L.params_of(ch, in_type) if n not in L.STRUCTURAL
    )


@lru_cache(maxsize=None)
def count(s: L.State, m: int, b: int) -> tuple[int, int]:
    if s.done:
        return (1, 1) if (s.nops == m and s.nq == b) else (0, 0)
    top = s.stack[-1].typ if s.stack else None
    ns = nc = 0
    for ch, nx, _ in L.choices(s):
        if nx.nops > m or nx.nq > b:
            continue
        a, c = count(nx, m, b)
        ns += a
        nc += c * _combos(ch, top)
    return ns, nc


def strata() -> list[tuple[int, int]]:
    return [
        (b, m)
        for b in (1, 2)
        for m in range(1, L.MAX_OPS + 1)
        if count(L.INIT, m, b)[0] > 0
    ]


def sample_one(rng: random.Random, m: int, b: int) -> L.Plan:
    s, groups = L.INIT, []
    while not s.done:
        top = s.stack[-1].typ if s.stack else None
        opts = [
            (ch, nx, count(nx, m, b)[0])
            for ch, nx, _ in L.choices(s)
            if nx.nops <= m and nx.nq <= b
        ]
        opts = [o for o in opts if o[2] > 0]
        r = rng.randrange(sum(w for *_, w in opts))
        for ch, nx, w in opts:
            if r < w:
                break
            r -= w
        if ch[0] == L.Q:
            groups.append(L.Group(L.Q))
        else:
            impl = L.IMPL[ch[0]]
            ps = []
            for name in L.params_of(ch, top):
                ps.append(
                    (name, ch[1] if name == "col" else rng.choice(L.PARAMS[name][0]))
                )
            groups.append(L.Group(impl.op, impl.name, tuple(ps)))
        s = nx
    return L.canonicalize(tuple(groups))


def sample_random_valid(rng: random.Random) -> L.Plan:
    m = L.Machine()
    while not m.finished:
        m.feed(L.VOCAB[rng.choice(m.allowed())])
    return L.canonicalize(tuple(m.groups))


def sample_fast_corpus(n: int, n_val: int, seed: int) -> tuple[list, list]:
    rng = random.Random(seed)
    seen, out = set(), []
    target = n + n_val
    for _ in range(target * 16):
        p = sample_random_valid(rng)
        key = tuple(L.ids_of(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
            if len(out) >= target:
                break
    return out[:n], out[n : n + n_val]


def size_table(max_ops: int | None = None) -> list[dict]:
    lim = L.MAX_OPS if max_ops is None else min(int(max_ops), L.MAX_OPS)
    out = []
    for b in (1, 2):
        for m in range(1, lim + 1):
            a, c = count(L.INIT, m, b)
            if a > 0:
                out.append(
                    {
                        "branches": b,
                        "ops": m,
                        "structures_ordered": a,
                        "configs_ordered": c,
                    }
                )
    return out


def sample_corpus(
    n: int,
    seed: int,
    *,
    holdout_mod: int = 100,
    n_valb: int = 20_000,
    exclude: set | None = None,
    keep: set | None = None,
) -> tuple[list, list]:
    rng = random.Random(seed)
    exclude = set(exclude or ())
    keep = set(keep or ())
    st = strata()
    cap = {k: count(L.INIT, k[1], k[0])[1] // 2 for k in st}
    quota = {k: 0 for k in st}
    left, open_ = n, list(st)
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for k in list(open_):
            add = min(share, cap[k] - quota[k], left)
            quota[k] += add
            left -= add
            if quota[k] >= cap[k]:
                open_.remove(k)
            if left == 0:
                break
    seen, train, valb = set(exclude), [], []
    for (b, m), q in quota.items():
        got, tries = 0, 0
        while got < q and tries < 50 * q + 1000:
            tries += 1
            p = sample_one(rng, m, b)
            key = tuple(L.ids_of(p))
            if key in seen:
                continue
            sk = L.structure_key(p)
            if sk not in keep and L.stable_hash(sk) % holdout_mod == 0:
                if len(valb) < n_valb:
                    seen.add(key)
                    valb.append(p)
                continue
            seen.add(key)
            train.append(p)
            got += 1
    while len(valb) < n_valb:
        b, m = rng.choice(st)
        p = sample_one(rng, m, b)
        sk = L.structure_key(p)
        key = tuple(L.ids_of(p))
        if key not in seen and sk not in keep and L.stable_hash(sk) % holdout_mod == 0:
            seen.add(key)
            valb.append(p)
    rng.shuffle(train)
    return train, valb
