from __future__ import annotations

from coat.optimizer import space as PC

MEMORY_BASELINE_PLANS: dict[str, str | None] = {
    "NoMemory": None,
    "ExpeL": "Q VECTOR vector:hnsw col:task n=8 vthr=0.0 JOIN join:fk INJECT inject:topk k=3 <eos>",
    "MemP": "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk MAP map:summary cover=16 view:full INJECT inject:topk k=5 <eos>",
    "A-MEM": "Q VECTOR vector:hnsw col:task n=8 vthr=0.0 JOIN join:fk GRAPH graph:bfs depth=1 fanout=3 dir:both INJECT inject:topk k=5 <eos>",
    "ExpHarness": "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk RERANK rerank:utility MAP map:compact INJECT inject:topk k=5 <eos>",
    "EXG": "Q VECTOR vector:hnsw col:task n=16 vthr=0.0 JOIN join:fk GRAPH graph:bfs depth=2 fanout=3 dir:forward RERANK rerank:colbert MAP map:actions INJECT inject:topk k=5 <eos>",
    "G-Memory": "Q VECTOR vector:hnsw col:task n=32 vthr=0.0 JOIN join:fk GRAPH graph:bfs depth=2 fanout=4 dir:both RERANK rerank:llm cover=16 view:full INJECT inject:topk k=10 <eos>",
}


def get_memory_baseline_config(name: str) -> dict | None:
    if name not in MEMORY_BASELINE_PLANS:
        raise KeyError(f"unknown memory baseline: {name}")
    raw = MEMORY_BASELINE_PLANS[name]
    if raw is None:
        return None
    return PC.canonical_config({PC.PLAN_FIELD: raw})


def all_memory_baselines() -> dict[str, dict | None]:
    return {name: get_memory_baseline_config(name) for name in MEMORY_BASELINE_PLANS}
