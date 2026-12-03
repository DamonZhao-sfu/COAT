from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from functools import lru_cache

PAD, BOS, EOS, Q, INJECT = "<pad>", "<bos>", "<eos>", "Q", "INJECT"
OPS = ("VECTOR", "GRAPH", "JOIN", "FILTER", "RERANK", "MAP")
TYPES = ("query", "task", "session", "step", "pair")

MAX_OPS = 10
MAX_Q = 2
MAX_LLM = 4
CHAIN_CAP = {"GRAPH": 1, "fk": 2, "FILTER": 2, "RERANK": 1, "MAP": 1}


PARAMS: dict[str, tuple[tuple, str | None]] = {
    "col": (("task", "step"), None),
    "n": ((4, 8, 16, 32, 64, 128), "log2"),
    "vthr": ((0.0, 0.5, 0.6, 0.7), "linear"),
    "depth": ((1, 2, 3, 4, 5, 6), "linear"),
    "fanout": ((1, 2, 3, 4, 5, 6), "log2"),
    "dir": (("forward", "backward", "both"), None),
    "width": ((1, 2, 4, 8), "log2"),
    "outcome": (("failure", "success"), None),
    "maxsteps": ((10, 20, 40), "log2"),
    "tau": ((0.4, 0.6, 0.8), "linear"),
    "cover": ((4, 8, 16, 32, 64, 256), "log2"),
    "view": (("task", "summary", "actions", "action_obs", "full"), None),
    "window": ((3, 5, 8), "linear"),
    "k": ((3, 5, 8, 10), "log2"),
    "budget": ((4096, 8192, 16384, 32768), "log2"),
}
STRUCTURAL = ("col",)


@dataclass(frozen=True)
class Impl:
    name: str
    op: str
    engine: str
    sig: dict
    llm: bool = False
    arity: int = 1
    trunc: bool = False


_SV = ("depth", "fanout", "dir")
_LLMP = ("cover", "view")
IMPLS: tuple[Impl, ...] = (
    Impl("vector:hnsw", "VECTOR", "vector", {"query": (None, ("col", "n", "vthr"))}),
    Impl("vector:ivf", "VECTOR", "vector", {"query": (None, ("col", "n", "vthr"))}),
    Impl(
        "graph:bfs",
        "GRAPH",
        "graph",
        {
            "task": ("task", _SV),
            "session": ("session", _SV),
            "step": ("step", ("depth", "dir")),
        },
    ),
    Impl(
        "graph:best_first",
        "GRAPH",
        "graph",
        {"task": ("task", _SV), "session": ("session", _SV)},
    ),
    Impl(
        "graph:beam",
        "GRAPH",
        "graph",
        {"task": ("task", _SV + ("width",)), "session": ("session", _SV + ("width",))},
    ),
    Impl(
        "join:fk",
        "JOIN",
        "relational",
        {"task": ("session", ()), "step": ("session", ()), "session": ("step", ())},
    ),
    Impl(
        "join:key_session", "JOIN", "relational", {"session": ("session", ())}, arity=2
    ),
    Impl("join:key_pair", "JOIN", "relational", {"session": ("pair", ())}, arity=2),
    Impl(
        "join:llm", "JOIN", "semantic", {"session": ("pair", _LLMP)}, llm=True, arity=2
    ),
    Impl(
        "filter:outcome", "FILTER", "relational", {"session": ("session", ("outcome",))}
    ),
    Impl(
        "filter:max_steps",
        "FILTER",
        "relational",
        {"session": ("session", ("maxsteps",))},
    ),
    Impl(
        "filter:llm",
        "FILTER",
        "semantic",
        {t: (t, ("tau",) + _LLMP) for t in ("session", "pair")},
        llm=True,
        trunc=True,
    ),
    Impl("rerank:utility", "RERANK", "relational", {"session": ("session", ())}),
    Impl(
        "rerank:colbert",
        "RERANK",
        "vector",
        {t: (t, ()) for t in ("task", "session", "step")},
    ),
    Impl(
        "rerank:cross",
        "RERANK",
        "semantic",
        {t: (t, ()) for t in ("task", "session", "step", "pair")},
    ),
    Impl(
        "rerank:llm",
        "RERANK",
        "semantic",
        {t: (t, _LLMP) for t in ("task", "session", "step", "pair")},
        llm=True,
    ),
    Impl("map:subgoals", "MAP", "semantic", {"query": ("query", ())}, llm=True),
    Impl("map:compact", "MAP", "relational", {"session": ("session", ())}),
    Impl("map:drop_thought", "MAP", "relational", {"session": ("session", ())}),
    Impl("map:action_obs", "MAP", "relational", {"session": ("session", ())}),
    Impl("map:actions", "MAP", "relational", {"session": ("session", ())}),
    Impl("map:step_window", "MAP", "relational", {"session": ("session", ("window",))}),
    Impl("map:extract", "MAP", "semantic", {"session": ("session", _LLMP)}, llm=True),
    Impl("map:summary", "MAP", "semantic", {"session": ("session", _LLMP)}, llm=True),
    Impl("map:first_div", "MAP", "semantic", {"pair": ("pair", _LLMP)}, llm=True),
    Impl(
        "inject:topk",
        "INJECT",
        "-",
        {"session": (None, ("k",)), "pair": (None, ("k",))},
    ),
    Impl(
        "inject:budget",
        "INJECT",
        "-",
        {"session": (None, ("budget",)), "pair": (None, ("budget",))},
    ),
)
IMPL = {i.name: i for i in IMPLS}
NONTRUNC_FILTER_ORDER = {"filter:outcome": 0, "filter:max_steps": 1}


def ptoken(name: str, value) -> str:
    return f"{name}:{value}" if PARAMS[name][1] is None else f"{name}={value}"


def _vocab() -> tuple[str, ...]:
    v = [PAD, BOS, EOS, Q, *OPS, INJECT]
    v += [i.name for i in IMPLS]
    for name, (vals, _) in PARAMS.items():
        v += [ptoken(name, x) for x in vals]
    return tuple(v)


VOCAB = _vocab()
INDEX = {t: i for i, t in enumerate(VOCAB)}


@dataclass(frozen=True)
class Group:
    op: str
    impl: str | None = None
    params: tuple = ()

    def tokens(self) -> list[str]:
        if self.op == Q:
            return [Q]
        return [self.op, self.impl, *(ptoken(n, v) for n, v in self.params)]


Plan = tuple


def tokens_of(plan: Plan) -> list[str]:
    return [t for g in plan for t in g.tokens()] + [EOS]


def ids_of(plan: Plan) -> list[int]:
    return [INDEX[t] for t in tokens_of(plan)]


def structure_key(plan: Plan) -> str:
    s = [
        t
        for g in plan
        for t in ([g.op, g.impl] if g.impl else [g.op])
        + [ptoken(n, v) for n, v in g.params if n in STRUCTURAL]
    ]
    return " ".join(s)


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


@dataclass(frozen=True)
class Chain:
    typ: str
    counts: tuple = (0, 0, 0, 0, 0)
    last: tuple = ("Q", None)


_CIDX = {"GRAPH": 0, "fk": 1, "FILTER": 2, "RERANK": 3, "MAP": 4}


@dataclass(frozen=True)
class State:
    stack: tuple = ()
    nq: int = 0
    nops: int = 0
    nllm: int = 0
    done: bool = False


INIT = State()


def _cap_key(impl: Impl) -> str | None:
    if impl.name == "join:fk":
        return "fk"
    if impl.op in ("GRAPH", "FILTER", "RERANK") or (
        impl.op == "MAP" and impl.name != "map:subgoals"
    ):
        return impl.op
    return None


def _unary_ok(impl: Impl, top: Chain) -> bool:
    last, last_in = top.last
    if impl.name == last:
        return False
    if impl.name == "map:subgoals" and last != "Q":
        return False
    li = IMPL.get(last)
    content_map = li is not None and li.op == "MAP" and li.name != "map:subgoals"
    if impl.name in NONTRUNC_FILTER_ORDER:
        if (
            last in NONTRUNC_FILTER_ORDER
            and NONTRUNC_FILTER_ORDER[impl.name] < NONTRUNC_FILTER_ORDER[last]
        ):
            return False
        if content_map:
            return False
    if impl.name == "join:fk":
        if last == "join:fk" and last_in == "session" and top.typ == "step":
            return False
        if last == "graph:bfs" and top.typ == "step":
            return False
        if content_map:
            return False
    return True


Choice = tuple


@lru_cache(maxsize=None)
def choices(s: State) -> tuple[tuple[Choice, State, int], ...]:
    if s.done:
        return ()
    out = []
    st = s.stack
    if s.nq < MAX_Q and (not st or (len(st) == 1 and st[0].typ == "session")):
        out.append(((Q,), replace(s, stack=st + (Chain("query"),), nq=s.nq + 1), 1))
    if not st:
        return tuple(out)
    top = st[-1]
    if len(st) == 1 and top.typ in ("session", "pair"):
        for name in ("inject:topk", "inject:budget"):
            out.append(((name, None), replace(s, stack=(), done=True), 3))
    if s.nops >= MAX_OPS:
        return tuple(out)
    if len(st) == 2 and st[0].typ == "session" and top.typ == "session":
        for name in ("join:key_session", "join:key_pair", "join:llm"):
            impl = IMPL[name]
            if s.nllm + impl.llm > MAX_LLM:
                continue
            o, params = impl.sig["session"]
            out.append(
                (
                    (name, None),
                    replace(
                        s,
                        stack=(Chain(o, last=("key", "session")),),
                        nops=s.nops + 1,
                        nllm=s.nllm + impl.llm,
                    ),
                    2 + len(params),
                )
            )
    for impl in IMPLS:
        if impl.arity != 1 or impl.op == INJECT or top.typ not in impl.sig:
            continue
        if s.nllm + impl.llm > MAX_LLM or not _unary_ok(impl, top):
            continue
        ck = _cap_key(impl)
        counts = list(top.counts)
        if ck is not None:
            if counts[_CIDX[ck]] >= CHAIN_CAP[ck]:
                continue
            counts[_CIDX[ck]] += 1
        out_t, params = impl.sig[top.typ]
        for col in PARAMS["col"][0] if out_t is None else (None,):
            o = col if out_t is None else out_t
            ch = Chain(o, tuple(counts), (impl.name, top.typ))
            nxt = replace(
                s, stack=st[:-1] + (ch,), nops=s.nops + 1, nllm=s.nllm + impl.llm
            )
            out.append(((impl.name, col), nxt, 2 + len(params)))
    return tuple(out)


INF = 10**9


@lru_cache(maxsize=None)
def min_tokens(s: State) -> int:
    if s.done:
        return 1
    return min((n + min_tokens(nx) for _, nx, n in choices(s)), default=INF)


@lru_cache(maxsize=None)
def max_tokens(s: State) -> int:
    if s.done:
        return 1
    vals = [n + max_tokens(nx) for _, nx, n in choices(s) if min_tokens(nx) < INF]
    return max(vals, default=-INF)


MAX_SEQ = max_tokens(INIT)
MAX_LEN = MAX_SEQ + 1


def params_of(choice: Choice, in_type: str | None) -> tuple[str, ...]:
    if choice[0] == Q:
        return ()
    impl = IMPL[choice[0]]
    return impl.sig["session" if impl.arity == 2 else in_type][1]


@dataclass
class Machine:
    remaining: int = MAX_SEQ
    state: State = INIT
    pending: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    finished: bool = False

    def _top_type(self) -> str | None:
        return self.state.stack[-1].typ if self.state.stack else None

    def _viable(self) -> list[tuple[Choice, State, int, list[str]]]:
        p, res = self.pending, []
        for ch, nx, n in choices(self.state):
            if n + min_tokens(nx) > self.remaining + len(p):
                continue
            head = _head(ch)
            k = min(len(p), len(head))
            if head[:k] == p[:k]:
                res.append((ch, nx, n, head))
        return res

    def _expected(self) -> frozenset:
        if self.finished:
            return frozenset()
        return _expected(self.state, tuple(self.pending), self.remaining)

    def allowed(self) -> list[int]:
        return (
            _allowed_ids(self.state, tuple(self.pending), self.remaining)
            if not self.finished
            else []
        )

    def feed(self, tok: str) -> None:
        if tok not in self._expected():
            raise ValueError(
                f"illegal token {tok!r} after {self.pending} in state {self.state}"
            )
        self.remaining -= 1
        if tok == EOS:
            self.finished = True
            return
        self.pending.append(tok)
        done = [
            (ch, nx)
            for ch, nx, n, head in _viable_c(
                self.state, tuple(self.pending), self.remaining
            )
            if n == len(self.pending) and len(head) <= n
        ]
        if done:
            ch, nx = done[0]
            self.groups.append(_group_from(self.pending, ch))
            self.state, self.pending = nx, []


@lru_cache(maxsize=1_000_000)
def _viable_c(state: State, pending: tuple, remaining: int) -> tuple:
    res = []
    for ch, nx, n in choices(state):
        if n + min_tokens(nx) > remaining + len(pending):
            continue
        head = _head(ch)
        k = min(len(pending), len(head))
        if tuple(head[:k]) == pending[:k]:
            res.append((ch, nx, n, tuple(head)))
    return tuple(res)


@lru_cache(maxsize=1_000_000)
def _expected(state: State, pending: tuple, remaining: int) -> frozenset:
    if state.done:
        return frozenset({EOS})
    top = state.stack[-1].typ if state.stack else None
    nxt = set()
    for ch, _, _, head in _viable_c(state, pending, remaining):
        if len(pending) < len(head):
            nxt.add(head[len(pending)])
        else:
            names = [x for x in params_of(ch, top) if x not in STRUCTURAL]
            name = names[len(pending) - len(head)]
            nxt.update(ptoken(name, v) for v in PARAMS[name][0])
    return frozenset(nxt)


@lru_cache(maxsize=1_000_000)
def _allowed_ids(state: State, pending: tuple, remaining: int) -> list[int]:
    return sorted(INDEX[t] for t in _expected(state, pending, remaining))


def _head(ch: Choice) -> list[str]:
    if ch[0] == Q:
        return [Q]
    return [IMPL[ch[0]].op, ch[0]] + ([ptoken("col", ch[1])] if ch[1] else [])


def _group_from(toks: list[str], ch: Choice) -> Group:
    if ch[0] == Q:
        return Group(Q)
    vals = []
    for t in toks[2:]:
        name, v = t.split(":", 1) if ":" in t else t.split("=", 1)
        dom = PARAMS[name][0]
        vals.append((name, next(x for x in dom if str(x) == v)))
    return Group(IMPL[ch[0]].op, ch[0], tuple(vals))


def parse(tokens: list[str]) -> Plan:
    m = Machine()
    for t in tokens:
        m.feed(t)
    if not m.finished:
        raise ValueError("sequence does not end with EOS")
    return tuple(m.groups)


def _split(plan: Plan):
    qs = [i for i, g in enumerate(plan) if g.op == Q]
    if len(qs) < 2:
        return None
    j = next(
        i
        for i, g in enumerate(plan)
        if g.impl in ("join:key_session", "join:key_pair", "join:llm")
    )
    return plan[: qs[1]], plan[qs[1] : j], plan[j:]


def canonicalize(plan: Plan) -> Plan:
    parts = _split(plan)
    if parts is None:
        return plan
    a, b, rest = parts
    ia = [INDEX[t] for g in a for t in g.tokens()]
    ib = [INDEX[t] for g in b for t in g.tokens()]
    return plan if ia <= ib else b + a + rest


def is_canonical(plan: Plan) -> bool:
    return canonicalize(plan) == plan


def validate(plan: Plan) -> list[str]:
    try:
        if parse(tokens_of(plan)) != plan:
            return ["roundtrip"]
    except ValueError as e:
        return [f"illegal: {e}"]
    return [] if is_canonical(plan) else ["C6"]


def _p(text: str) -> Plan:
    return canonicalize(parse(text.split() + [EOS]))


SEEDS: dict[str, Plan] = {
    "A": _p(
        "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 GRAPH graph:bfs depth=1 fanout=5 dir:both JOIN join:fk "
        "FILTER filter:outcome outcome:success RERANK rerank:utility MAP map:action_obs INJECT inject:topk k=5"
    ),
    "B": _p(
        "Q VECTOR vector:hnsw col:task n=8 vthr=0.0 GRAPH graph:bfs depth=1 fanout=5 dir:both JOIN join:fk "
        "FILTER filter:outcome outcome:failure "
        "Q VECTOR vector:hnsw col:task n=8 vthr=0.0 GRAPH graph:bfs depth=1 fanout=5 dir:both JOIN join:fk "
        "FILTER filter:outcome outcome:success "
        "JOIN join:key_pair MAP map:first_div cover=16 view:action_obs INJECT inject:topk k=3"
    ),
    "C": _p(
        "Q VECTOR vector:hnsw col:task n=8 vthr=0.0 JOIN join:fk "
        "Q MAP map:subgoals VECTOR vector:hnsw col:step n=16 vthr=0.0 JOIN join:fk "
        "GRAPH graph:bfs depth=1 fanout=5 dir:both "
        "JOIN join:key_session FILTER filter:llm tau=0.6 cover=16 view:summary RERANK rerank:colbert "
        "INJECT inject:budget budget=8192"
    ),
}


_DIR = {"Forward": "forward", "Backward": "backward", "Both": "both"}
_GRAPH = {"BFS": "graph:bfs", "best-first": "graph:best_first", "beam": "graph:beam"}
_RANK = {
    "ColBERT": "rerank:colbert",
    "cross-encoder": "rerank:cross",
    "LLM": "rerank:llm",
}


def from_v080(c: dict) -> Plan | None:
    g = [
        Group(Q),
        Group(
            "VECTOR",
            "vector:hnsw" if c["vector_index"] == "HNSW" else "vector:ivf",
            (("col", "task"), ("n", c["seed_count"]), ("vthr", 0.0)),
        ),
        Group("JOIN", "join:fk"),
    ]
    if c["filter_pre"] == "LLM":
        g.append(
            Group(
                "FILTER",
                "filter:llm",
                (("tau", c["threshold_pre"]), ("cover", 16), ("view", "summary")),
            )
        )
    if c["graph_impl"] == "MCTS":
        return None
    if c["graph_impl"] != "none":
        impl = _GRAPH[c["graph_impl"]]
        ps = [
            ("depth", c["depth"]),
            ("fanout", c["fanout"]),
            ("dir", _DIR[c["graph_direction"]]),
        ]
        if impl == "graph:beam":
            ps.append(("width", c["beam_width"]))
        g.append(Group("GRAPH", impl, tuple(ps)))
    if c.get("filter_post") == "LLM":
        g.append(
            Group(
                "FILTER",
                "filter:llm",
                (("tau", c["threshold_post"]), ("cover", 16), ("view", "summary")),
            )
        )
    if c["rank_impl"] != "none":
        r = _RANK[c["rank_impl"]]
        view = {"desc": "task", "summary": "summary", "card": "full"}.get(
            c["view_rank"]
        )
        g.append(
            Group(
                "RERANK",
                r,
                (("cover", 256), ("view", view)) if r == "rerank:llm" else (),
            )
        )
    unit, ex = c["retrieval_unit"], c["extract"]
    if unit == "window":
        g.append(Group("MAP", "map:step_window", (("window", 5),)))
    elif unit == "actions":
        g.append(Group("MAP", "map:actions"))
    elif ex != "none":
        g.append(
            Group("MAP", "map:compact")
            if ex == "rule"
            else Group("MAP", "map:extract", (("cover", 256), ("view", "full")))
        )
    g.append(Group(INJECT, "inject:topk", (("k", c["returned_k"]),)))
    return tuple(g)
