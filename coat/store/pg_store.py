from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np


@dataclass
class TrajectoryItem:
    item_id: int
    item_type: str
    task_id: int
    score: float
    success: bool
    n_steps: int
    final_score: float
    text: str
    summary: str
    steps: list[dict]
    embedding: np.ndarray | None = None
    session_id: int | None = None


EDGE_TYPE_BY_NODE: dict[str, int] = {
    "task": 0,
    "session": 1,
    "step": 2,
}


class TriDBStore:
    """PostgreSQL 16 + pgvector trajectory store client.

    Executes SQL-portable vector search (HNSW / IVFFlat via pgvector) and typed
    graph traversals over ``edge_prop`` on standard PostgreSQL 16 without requiring
    custom server binaries. The optional ``vid`` columns in ``sql/schema.sql``
    preserve schema compatibility with TriDB's native graph storage extension.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn)

    def _load_steps_for_sessions(self, cur, session_ids: list[int]) -> dict[int, list[dict]]:
        if not session_ids:
            return {}
        cur.execute(
            """
            SELECT session_id, ord, thought, action, observation, score
            FROM step
            WHERE session_id = ANY(%s)
            ORDER BY session_id, ord
            """,
            (session_ids,),
        )
        by_sess: dict[int, list[dict]] = {}
        for r in cur.fetchall():
            by_sess.setdefault(int(r[0]), []).append(
                {
                    "ord": int(r[1]),
                    "thought": str(r[2] or ""),
                    "action": str(r[3] or ""),
                    "observation": str(r[4] or ""),
                    "score": float(r[5] or 0.0),
                }
            )
        return by_sess

    def list_train_sessions(
        self, env: str, limit: int | None = None
    ) -> list[TrajectoryItem]:
        """Return TRAIN-split session trajectories for offline baseline indexing (e.g., ExpeL, Mem^p)."""
        with self._connect() as conn, conn.cursor() as cur:
            if limit is not None:
                cur.execute(
                    """
                    SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary, s.initial_observation
                    FROM session s
                    JOIN task t ON t.id = s.task_id
                    WHERE t.env = %s AND t.split = 'train' AND t.held_out = FALSE
                    ORDER BY s.id
                    LIMIT %s
                    """,
                    (env, int(limit)),
                )
            else:
                cur.execute(
                    """
                    SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary, s.initial_observation
                    FROM session s
                    JOIN task t ON t.id = s.task_id
                    WHERE t.env = %s AND t.split = 'train' AND t.held_out = FALSE
                    ORDER BY s.id
                    """,
                    (env,),
                )
            rows = cur.fetchall()
            sess_ids = [int(r[0]) for r in rows]
            steps_by_sess = self._load_steps_for_sessions(cur, sess_ids)
        return [
            TrajectoryItem(
                item_id=int(r[0]),
                item_type="session",
                task_id=int(r[1]),
                score=1.0,
                success=bool(r[2]),
                n_steps=int(r[3] or 0),
                final_score=float(r[4] or 0.0),
                text=str(r[5] or r[6] or ""),
                summary=str(r[5] or ""),
                steps=steps_by_sess.get(int(r[0]), []),
                session_id=int(r[0]),
            )
            for r in rows
        ]

    def vector_search(
        self,
        query_emb: np.ndarray,
        *,
        env: str,
        col: str = "task",
        top_n: int = 16,
        vthr: float = 0.0,
        exclude_task_id: int | None = None,
        index_kind: str = "hnsw",
    ) -> list[TrajectoryItem]:
        vec_literal = (
            "[" + ",".join(f"{float(v):.6f}" for v in query_emb.tolist()) + "]"
        )
        table = "task" if col == "task" else "step"
        emb_col = "emb_ivf" if index_kind == "ivf" else "emb"
        with self._connect() as conn, conn.cursor() as cur:
            if index_kind == "ivf":
                cur.execute("SET LOCAL ivfflat.probes = 10")
            else:
                ef_search = max(64, int(top_n))
                cur.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
            if table == "task":
                cur.execute(
                    f"""
                    SELECT id, id, description, 1.0 - ({emb_col} <=> %s::vector) AS sim
                    FROM task
                    WHERE env = %s AND split = 'train' AND held_out = FALSE
                      AND {emb_col} IS NOT NULL AND (%s::int IS NULL OR id <> %s::int)
                    ORDER BY {emb_col} <=> %s::vector
                    LIMIT %s
                    """,
                    (
                        vec_literal,
                        env,
                        exclude_task_id,
                        exclude_task_id,
                        vec_literal,
                        top_n,
                    ),
                )
                rows = cur.fetchall()
                return [
                    TrajectoryItem(
                        item_id=int(r[0]),
                        item_type="task",
                        task_id=int(r[1]),
                        score=float(r[3]),
                        success=True,
                        n_steps=0,
                        final_score=0.0,
                        text=str(r[2] or ""),
                        summary=str(r[2] or ""),
                        steps=[],
                    )
                    for r in rows
                    if float(r[3]) >= vthr
                ]
            cur.execute(
                f"""
                SELECT st.id, s.task_id, st.action, st.observation, 1.0 - (st.{emb_col} <=> %s::vector) AS sim,
                       s.success, s.n_steps, s.final_score, st.session_id, st.thought
                FROM step st
                JOIN session s ON s.id = st.session_id
                JOIN task t ON t.id = s.task_id
                WHERE t.env = %s AND t.split = 'train' AND t.held_out = FALSE
                  AND st.{emb_col} IS NOT NULL AND (%s::int IS NULL OR t.id <> %s::int)
                ORDER BY st.{emb_col} <=> %s::vector
                LIMIT %s
                """,
                (
                    vec_literal,
                    env,
                    exclude_task_id,
                    exclude_task_id,
                    vec_literal,
                    top_n,
                ),
            )
            rows = cur.fetchall()
            return [
                TrajectoryItem(
                    item_id=int(r[0]),
                    item_type="step",
                    task_id=int(r[1]),
                    score=float(r[4]),
                    success=bool(r[5]),
                    n_steps=int(r[6] or 0),
                    final_score=float(r[7] or 0.0),
                    text=f"Action: {r[2]}\nObservation: {r[3]}",
                    summary=str(r[2] or ""),
                    steps=[
                        {
                            "thought": str(r[9] or ""),
                            "action": str(r[2] or ""),
                            "observation": str(r[3] or ""),
                        }
                    ],
                    session_id=int(r[8]),
                )
                for r in rows
                if float(r[4]) >= vthr
            ]

    def join_fk_to_sessions(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        if not items:
            return []
        step_session_ids = sorted(
            {int(it.session_id) for it in items if it.item_type == "step" and it.session_id is not None}
        )
        task_ids = sorted({it.task_id for it in items})
        score_by_sess: dict[int, float] = {}
        score_by_task: dict[int, float] = {}
        for it in items:
            if it.session_id is not None:
                score_by_sess[int(it.session_id)] = max(
                    score_by_sess.get(int(it.session_id), -1e9), it.score
                )
            score_by_task[it.task_id] = max(
                score_by_task.get(it.task_id, -1e9), it.score
            )
        with self._connect() as conn, conn.cursor() as cur:
            if step_session_ids and all(it.item_type == "step" for it in items):
                cur.execute(
                    """
                    SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary, s.initial_observation
                    FROM session s
                    JOIN task t ON t.id = s.task_id
                    WHERE s.id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                    """,
                    (step_session_ids,),
                )
            else:
                cur.execute(
                    """
                    SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary, s.initial_observation
                    FROM session s
                    JOIN task t ON t.id = s.task_id
                    WHERE s.task_id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                    """,
                    (task_ids,),
                )
            rows = cur.fetchall()
            sess_ids = [int(r[0]) for r in rows]
            steps_by_sess = self._load_steps_for_sessions(cur, sess_ids)
        out = []
        for r in rows:
            sid, tid = int(r[0]), int(r[1])
            sc = score_by_sess.get(sid, score_by_task.get(tid, 0.0))
            out.append(
                TrajectoryItem(
                    item_id=sid,
                    item_type="session",
                    task_id=tid,
                    score=sc,
                    success=bool(r[2]),
                    n_steps=int(r[3] or 0),
                    final_score=float(r[4] or 0.0),
                    text=str(r[5] or r[6] or ""),
                    summary=str(r[5] or ""),
                    steps=steps_by_sess.get(sid, []),
                    session_id=sid,
                )
            )
        out.sort(key=lambda x: -x.score)
        return out

    def join_fk_to_steps(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        if not items:
            return []
        session_ids = sorted(
            {int(it.session_id if it.session_id is not None else it.item_id) for it in items}
        )
        score_by_sess: dict[int, float] = {}
        for it in items:
            sid = int(it.session_id if it.session_id is not None else it.item_id)
            score_by_sess[sid] = max(score_by_sess.get(sid, -1e9), it.score)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT st.id, s.task_id, st.action, st.observation, st.thought,
                       s.success, s.n_steps, s.final_score, st.session_id
                FROM step st
                JOIN session s ON s.id = st.session_id
                JOIN task t ON t.id = s.task_id
                WHERE st.session_id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                ORDER BY st.session_id, st.ord
                """,
                (session_ids,),
            )
            rows = cur.fetchall()
        out = [
            TrajectoryItem(
                item_id=int(r[0]),
                item_type="step",
                task_id=int(r[1]),
                score=score_by_sess.get(int(r[8]), 0.0),
                success=bool(r[5]),
                n_steps=int(r[6] or 0),
                final_score=float(r[7] or 0.0),
                text=f"Action: {r[2]}\nObservation: {r[3]}",
                summary=str(r[2] or ""),
                steps=[
                    {
                        "thought": str(r[4] or ""),
                        "action": str(r[2] or ""),
                        "observation": str(r[3] or ""),
                    }
                ],
                session_id=int(r[8]),
            )
            for r in rows
        ]
        out.sort(key=lambda x: -x.score)
        return out

    def _fetch_neighbors(
        self, cur, ids: list[int], *, direction: str, limit: int, edge_type: int | None = None
    ) -> list[tuple[int, int, float]]:
        et_clause = " AND edge_type = %s" if edge_type is not None else ""
        if direction == "backward":
            sql = f"SELECT dst, src, weight FROM edge_prop WHERE dst = ANY(%s){et_clause} ORDER BY weight DESC LIMIT %s"
            params = (ids, edge_type, limit) if edge_type is not None else (ids, limit)
            cur.execute(sql, params)
        elif direction == "both":
            sql = (
                f"SELECT src AS u, dst AS v, weight FROM edge_prop WHERE src = ANY(%s){et_clause} "
                "UNION ALL "
                f"SELECT dst AS u, src AS v, weight FROM edge_prop WHERE dst = ANY(%s){et_clause} "
                "ORDER BY weight DESC LIMIT %s"
            )
            params = (
                (ids, edge_type, ids, edge_type, limit)
                if edge_type is not None
                else (ids, ids, limit)
            )
            cur.execute(sql, params)
        else:
            sql = f"SELECT src, dst, weight FROM edge_prop WHERE src = ANY(%s){et_clause} ORDER BY weight DESC LIMIT %s"
            params = (ids, edge_type, limit) if edge_type is not None else (ids, limit)
            cur.execute(sql, params)
        return [(int(r[0]), int(r[1]), float(r[2] or 0.5)) for r in cur.fetchall()]

    def _hydrate_items(
        self, cur, seed_type: str, next_ids: list[int], weight_map: dict[int, float]
    ) -> list[TrajectoryItem]:
        if not next_ids:
            return []
        items: list[TrajectoryItem] = []
        if seed_type == "task":
            cur.execute(
                """
                SELECT t.id, t.description
                FROM task t
                WHERE t.id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                """,
                (next_ids,),
            )
            for r in cur.fetchall():
                nid = int(r[0])
                items.append(
                    TrajectoryItem(
                        item_id=nid,
                        item_type="task",
                        task_id=nid,
                        score=weight_map.get(nid, 0.5),
                        success=True,
                        n_steps=0,
                        final_score=0.0,
                        text=str(r[1] or ""),
                        summary=str(r[1] or ""),
                        steps=[],
                    )
                )
        elif seed_type == "step":
            cur.execute(
                """
                SELECT st.id, s.task_id, st.action, st.observation,
                       s.success, s.n_steps, s.final_score, st.session_id, st.thought
                FROM step st
                JOIN session s ON s.id = st.session_id
                JOIN task t ON t.id = s.task_id
                WHERE st.id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                """,
                (next_ids,),
            )
            for r in cur.fetchall():
                nid = int(r[0])
                items.append(
                    TrajectoryItem(
                        item_id=nid,
                        item_type="step",
                        task_id=int(r[1]),
                        score=weight_map.get(nid, 0.5),
                        success=bool(r[4]),
                        n_steps=int(r[5] or 0),
                        final_score=float(r[6] or 0.0),
                        text=f"Action: {r[2]}\nObservation: {r[3]}",
                        summary=str(r[2] or ""),
                        steps=[
                            {
                                "thought": str(r[8] or ""),
                                "action": str(r[2] or ""),
                                "observation": str(r[3] or ""),
                            }
                        ],
                        session_id=int(r[7]),
                    )
                )
        else:
            cur.execute(
                """
                SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary
                FROM session s
                JOIN task t ON t.id = s.task_id
                WHERE s.id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                """,
                (next_ids,),
            )
            rows = cur.fetchall()
            steps_by_sess = self._load_steps_for_sessions(cur, [int(r[0]) for r in rows])
            for r in rows:
                sid = int(r[0])
                items.append(
                    TrajectoryItem(
                        item_id=sid,
                        item_type="session",
                        task_id=int(r[1]),
                        score=weight_map.get(sid, 0.5),
                        success=bool(r[2]),
                        n_steps=int(r[3] or 0),
                        final_score=float(r[4] or 0.0),
                        text=str(r[5] or ""),
                        summary=str(r[5] or ""),
                        steps=steps_by_sess.get(sid, []),
                        session_id=sid,
                    )
                )
        return items

    def graph_expand(
        self,
        seeds: list[TrajectoryItem],
        *,
        depth: int = 1,
        fanout: int = 4,
        direction: str = "forward",
        mode: str = "bfs",
        width: int = 4,
    ) -> list[TrajectoryItem]:
        if not seeds or depth <= 0:
            return list(seeds)
        seen = {it.item_id: it for it in seeds}
        seed_type = seeds[0].item_type
        edge_type = EDGE_TYPE_BY_NODE.get(seed_type)
        with self._connect() as conn, conn.cursor() as cur:
            if mode == "best_first":
                heap: list[tuple[float, int, int, TrajectoryItem]] = []
                tie = 0
                for s in seeds:
                    heapq.heappush(heap, (-s.score, 0, tie, s))
                    tie += 1
                budget = max(len(seeds) * (1 + depth * fanout), len(seeds))
                while heap and len(seen) < budget:
                    _, d, _, node = heapq.heappop(heap)
                    if d >= depth:
                        continue
                    nbrs = self._fetch_neighbors(
                        cur,
                        [node.item_id],
                        direction=direction,
                        limit=fanout,
                        edge_type=edge_type,
                    )
                    next_ids = list(
                        dict.fromkeys(v for _, v, _ in nbrs if v not in seen)
                    )
                    weight_map = {
                        v: node.score * 0.85 + w * 0.15 for _, v, w in nbrs
                    }
                    for cand in self._hydrate_items(cur, seed_type, next_ids, weight_map):
                        if cand.item_id not in seen:
                            seen[cand.item_id] = cand
                            heapq.heappush(heap, (-cand.score, d + 1, tie, cand))
                            tie += 1
                return sorted(seen.values(), key=lambda x: -x.score)

            frontier = list(seeds)
            for _ in range(depth):
                if mode == "beam":
                    frontier = sorted(frontier, key=lambda x: -x.score)[:width]
                ids = [it.item_id for it in frontier]
                if not ids:
                    break
                nbrs = self._fetch_neighbors(
                    cur,
                    ids,
                    direction=direction,
                    limit=len(ids) * fanout,
                    edge_type=edge_type,
                )
                next_ids = list(
                    dict.fromkeys(v for _, v, _ in nbrs if v not in seen)
                )
                if not next_ids:
                    break
                weight_map = {v: w for _, v, w in nbrs}
                next_frontier = []
                for item in self._hydrate_items(cur, seed_type, next_ids, weight_map):
                    if item.item_id not in seen:
                        seen[item.item_id] = item
                        next_frontier.append(item)
                frontier = next_frontier
        return sorted(seen.values(), key=lambda x: -x.score)


class InMemoryTrajectoryStore:
    def __init__(
        self,
        sessions: list[TrajectoryItem],
        adjacency: dict[int, list[tuple[int, float]]],
    ):
        self.sessions = {s.item_id: s for s in sessions}
        self.by_task: dict[int, list[TrajectoryItem]] = {}
        for s in sessions:
            if s.session_id is None:
                s.session_id = s.item_id
            self.by_task.setdefault(s.task_id, []).append(s)
        self.adjacency = adjacency
        self.rev_adjacency: dict[int, list[tuple[int, float]]] = {}
        for src, edges in adjacency.items():
            for dst, w in edges:
                self.rev_adjacency.setdefault(dst, []).append((src, w))
        self._ids = [s.item_id for s in sessions]
        embs = [s.embedding for s in sessions if s.embedding is not None]
        self._mat = np.vstack(embs) if embs else np.zeros((0, 16), dtype=float)
        norms = np.linalg.norm(self._mat, axis=1, keepdims=True)
        self._norm_mat = (
            self._mat / np.maximum(norms, 1e-8) if len(self._mat) else self._mat
        )

    def vector_search(
        self,
        query_emb: np.ndarray,
        *,
        env: str = "",
        col: str = "task",
        top_n: int = 16,
        vthr: float = 0.0,
        exclude_task_id: int | None = None,
        index_kind: str = "hnsw",
    ) -> list[TrajectoryItem]:
        if len(self._norm_mat) == 0:
            return []
        q = np.asarray(query_emb, dtype=float)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = self._norm_mat @ q
        order = np.argsort(-sims)
        out = []
        for idx in order:
            sim = float(sims[idx])
            if sim < vthr:
                break
            s = self.sessions[self._ids[int(idx)]]
            if exclude_task_id is not None and s.task_id == exclude_task_id:
                continue
            out.append(
                TrajectoryItem(
                    item_id=s.item_id,
                    item_type="task" if col == "task" else "step",
                    task_id=s.task_id,
                    score=sim,
                    success=s.success,
                    n_steps=s.n_steps,
                    final_score=s.final_score,
                    text=s.text,
                    summary=s.summary,
                    steps=s.steps,
                    embedding=s.embedding,
                    session_id=s.item_id,
                )
            )
            if len(out) >= top_n:
                break
        return out

    def join_fk_to_sessions(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        seen: dict[int, TrajectoryItem] = {}
        for it in items:
            if it.item_type == "step" and it.session_id in self.sessions:
                candidates = [self.sessions[it.session_id]]
            else:
                candidates = self.by_task.get(it.task_id, ())
            for s in candidates:
                prev = seen.get(s.item_id)
                sc = max(it.score, prev.score) if prev is not None else it.score
                seen[s.item_id] = TrajectoryItem(
                    item_id=s.item_id,
                    item_type="session",
                    task_id=s.task_id,
                    score=sc,
                    success=s.success,
                    n_steps=s.n_steps,
                    final_score=s.final_score,
                    text=s.text,
                    summary=s.summary,
                    steps=s.steps,
                    embedding=s.embedding,
                    session_id=s.item_id,
                )
        return sorted(seen.values(), key=lambda x: -x.score)

    def join_fk_to_steps(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        out: list[TrajectoryItem] = []
        for it in items:
            sid = it.session_id if it.session_id is not None else it.item_id
            src = self.sessions.get(sid, it)
            for idx, st in enumerate(src.steps):
                out.append(
                    TrajectoryItem(
                        item_id=sid * 1000 + idx,
                        item_type="step",
                        task_id=src.task_id,
                        score=it.score,
                        success=src.success,
                        n_steps=src.n_steps,
                        final_score=src.final_score,
                        text=f"Action: {st.get('action', '')}\nObservation: {st.get('observation', '')}",
                        summary=str(st.get("action", "")),
                        steps=[dict(st)],
                        embedding=src.embedding,
                        session_id=sid,
                    )
                )
        return sorted(out, key=lambda x: -x.score)

    def list_train_sessions(
        self, env: str, limit: int | None = None
    ) -> list[TrajectoryItem]:
        vals = list(self.sessions.values())
        return vals[: int(limit)] if limit is not None else vals

    def _neighbors(self, node_id: int, direction: str) -> list[tuple[int, float]]:
        if direction == "backward":
            return list(self.rev_adjacency.get(node_id, ()))
        if direction == "both":
            merged: dict[int, float] = {}
            for nid, w in self.adjacency.get(node_id, ()):
                merged[nid] = max(merged.get(nid, -1e9), w)
            for nid, w in self.rev_adjacency.get(node_id, ()):
                merged[nid] = max(merged.get(nid, -1e9), w)
            return list(merged.items())
        return list(self.adjacency.get(node_id, ()))

    def graph_expand(
        self,
        seeds: list[TrajectoryItem],
        *,
        depth: int = 1,
        fanout: int = 4,
        direction: str = "forward",
        mode: str = "bfs",
        width: int = 4,
    ) -> list[TrajectoryItem]:
        if not seeds or depth <= 0:
            return list(seeds)
        seen = {s.item_id: s for s in seeds}
        if mode == "best_first":
            heap: list[tuple[float, int, int, TrajectoryItem]] = []
            tie = 0
            for s in seeds:
                heapq.heappush(heap, (-s.score, 0, tie, s))
                tie += 1
            budget = max(len(seeds) * (1 + depth * fanout), len(seeds))
            while heap and len(seen) < budget:
                _, d, _, cur = heapq.heappop(heap)
                if d >= depth:
                    continue
                nbrs = sorted(self._neighbors(cur.item_id, direction), key=lambda x: -x[1])[
                    :fanout
                ]
                for nid, w in nbrs:
                    if nid in seen or nid not in self.sessions:
                        continue
                    s = self.sessions[nid]
                    cand = TrajectoryItem(
                        item_id=s.item_id,
                        item_type=cur.item_type,
                        task_id=s.task_id,
                        score=cur.score * 0.85 + w * 0.15,
                        success=s.success,
                        n_steps=s.n_steps,
                        final_score=s.final_score,
                        text=s.text,
                        summary=s.summary,
                        steps=s.steps,
                        embedding=s.embedding,
                        session_id=s.item_id,
                    )
                    seen[nid] = cand
                    heapq.heappush(heap, (-cand.score, d + 1, tie, cand))
                    tie += 1
            return sorted(seen.values(), key=lambda x: -x.score)

        frontier = list(seeds)
        for _ in range(depth):
            if mode == "beam":
                frontier = sorted(frontier, key=lambda x: -x.score)[:width]
            next_frontier: list[TrajectoryItem] = []
            for cur in frontier:
                nbrs = sorted(self._neighbors(cur.item_id, direction), key=lambda x: -x[1])[
                    :fanout
                ]
                for nid, w in nbrs:
                    if nid in seen or nid not in self.sessions:
                        continue
                    s = self.sessions[nid]
                    cand = TrajectoryItem(
                        item_id=s.item_id,
                        item_type=cur.item_type,
                        task_id=s.task_id,
                        score=cur.score * 0.85 + w * 0.15,
                        success=s.success,
                        n_steps=s.n_steps,
                        final_score=s.final_score,
                        text=s.text,
                        summary=s.summary,
                        steps=s.steps,
                        embedding=s.embedding,
                        session_id=s.item_id,
                    )
                    seen[nid] = cand
                    next_frontier.append(cand)
            if not next_frontier:
                break
            frontier = next_frontier
        return sorted(seen.values(), key=lambda x: -x.score)
