from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from coat.grammar import lang as L
from coat.grammar import sampler as S
from coat.optimizer import space as PC
from coat.optimizer.acquisition import ObjectiveSpec, Observation

MAX_PROPOSALS = 8

TYPE_DOC = {
    "query": "task text query vector",
    "task": "stored task descriptions",
    "session": "stored agent trajectories",
    "step": "single action-observation steps",
    "pair": "contrastive trajectory pairs",
}

TASK_LINES = {
    "scienceworld": "An LLM agent solves ScienceWorld laboratory tasks.",
    "alfworld": "An LLM agent solves ALFWorld household navigation tasks.",
    "webshop": "An LLM agent solves WebShop product search tasks.",
}

SYSTEM_PROMPT = (
    "You are COAT's LLM Proposer for a typed trajectory-retrieval plan language. "
    "{task_line} Diagnose observed quality, token, and latency trade-offs and propose up to "
    "{max_proposals} new, diverse, grammar-valid postfix retrieval plans to extend the Pareto front. "
    'Return JSON only: {"diagnosis": "...", "proposals": [{"plan": "<tokens>", "rationale": "..."}]}'
)


@dataclass
class ProposerReply:
    proposals: list[dict]
    diagnosis: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    valid_count: int
    rejected_count: int


def parse_json_reply(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object found in reply")
    return json.loads(m.group(0))


def build_prompt(
    observations: Sequence[Observation],
    objective: ObjectiveSpec,
    *,
    round_index: int,
    dataset: str = "scienceworld",
    max_proposals: int = MAX_PROPOSALS,
) -> tuple[str, str]:
    measured = []
    for o in observations:
        k = PC.key_v2(o.config)
        measured.append(
            {
                "id": k[:10],
                "plan": PC.describe(o.config),
                "quality": round(float(o.q), 4),
                "tokens": round(float(o.t), 1),
                "latency_s": round(float(o.l), 2),
                "complete": bool(o.complete),
            }
        )
    ops = {}
    for impl in L.IMPLS:
        ops.setdefault(impl.op, []).append(
            {
                "implementation": impl.name,
                "engine": impl.engine,
                "llm": impl.llm,
                "arity": impl.arity,
            }
        )
    params = {
        name: {
            "values": list(vals),
            "kind": "categorical" if scale is None else "numeric",
        }
        for name, (vals, scale) in L.PARAMS.items()
    }
    body = {
        "round": round_index,
        "types": TYPE_DOC,
        "operators": ops,
        "parameters": params,
        "examples": {n: PC.describe(PC.config_of(p)) for n, p in L.SEEDS.items()},
        "measured_dev": measured,
    }
    system = SYSTEM_PROMPT.format(
        task_line=TASK_LINES.get(dataset, TASK_LINES["scienceworld"]),
        max_proposals=max_proposals,
    )
    return system, json.dumps(body, indent=1)


def validate_proposals(
    raw: object, measured_keys: set[str], max_proposals: int = MAX_PROPOSALS
) -> tuple[list[dict], int]:
    if not isinstance(raw, list):
        return [], 0
    legal, seen, rejected = [], set(), 0
    for item in raw[:max_proposals]:
        text = item.get("plan") if isinstance(item, dict) else item
        try:
            if not isinstance(text, str):
                raise TypeError("plan must be string")
            toks = text.split()
            if toks and toks[-1] != L.EOS:
                toks.append(L.EOS)
            cfg = PC.config_of(L.canonicalize(L.parse(toks)))
        except (ValueError, TypeError, KeyError):
            rejected += 1
            continue
        k = PC.key_v2(cfg)
        if k not in measured_keys and k not in seen:
            seen.add(k)
            legal.append(cfg)
    return legal, rejected


def _http_chat(
    url: str, api_key: str, model: str, system: str, user: str, timeout: float = 120.0
) -> tuple[str, int, int]:
    endpoint = url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    return (
        msg,
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def propose_with_llm(
    observations: Sequence[Observation],
    objective: ObjectiveSpec,
    *,
    round_index: int,
    dataset: str = "scienceworld",
    url: str = "",
    api_key: str = "",
    model: str = "Qwen/Qwen3.8-27B",
    max_proposals: int = MAX_PROPOSALS,
    offline_fallback: bool = False,
    seed: int = 0,
) -> ProposerReply:
    t0 = time.monotonic()
    measured_keys = {PC.key_v2(o.config) for o in observations}
    if not offline_fallback and url:
        system, user = build_prompt(
            observations,
            objective,
            round_index=round_index,
            dataset=dataset,
            max_proposals=max_proposals,
        )
        try:
            raw_text, in_tok, out_tok = _http_chat(url, api_key, model, system, user)
            parsed = parse_json_reply(raw_text)
            legal, rejected = validate_proposals(
                parsed.get("proposals", []), measured_keys, max_proposals=max_proposals
            )
            return ProposerReply(
                proposals=legal,
                diagnosis=str(parsed.get("diagnosis", "")),
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_s=time.monotonic() - t0,
                valid_count=len(legal),
                rejected_count=rejected,
            )
        except Exception:
            if not offline_fallback:
                raise

    space = PC.SpaceV2()
    ordered = sorted(observations, key=lambda o: (-o.q, o.t * o.l))
    parents = [o.config for o in ordered[: min(4, len(ordered))]]
    recombined = space.recombine(
        parents, seed=seed + round_index * 31, count=max_proposals * 4
    )
    rng = random.Random(seed + round_index * 97)
    candidates = []
    seen = set()
    for cfg in recombined:
        k = PC.key_v2(cfg)
        if k not in measured_keys and k not in seen:
            seen.add(k)
            candidates.append(cfg)
            if len(candidates) >= max_proposals:
                break
    if len(candidates) < max_proposals:
        for _ in range(64):
            cfg = PC.config_of(S.sample_random_valid(rng))
            k = PC.key_v2(cfg)
            if k not in measured_keys and k not in seen:
                seen.add(k)
                candidates.append(cfg)
                if len(candidates) >= max_proposals:
                    break
    return ProposerReply(
        proposals=candidates,
        diagnosis="offline-guided-proposal",
        input_tokens=0,
        output_tokens=0,
        latency_s=time.monotonic() - t0,
        valid_count=len(candidates),
        rejected_count=0,
    )
