from __future__ import annotations

from collections import deque
from dataclasses import dataclass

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


class TriDBStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn)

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
        with self._connect() as conn, conn.cursor() as cur:
            if index_kind == "ivf":
                cur.execute("SET LOCAL ivfflat.probes = 10")
            else:
                cur.execute("SET LOCAL hnsw.ef_search = 64")
            if table == "task":
                cur.execute(
                    """
                    SELECT id, id, description, 1.0 - (emb <=> %s::vector) AS sim
                    FROM task
                    WHERE env = %s AND split = 'train' AND held_out = FALSE AND (%s::int IS NULL OR id <> %s::int)
                    ORDER BY emb <=> %s::vector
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
                """
                SELECT st.id, s.task_id, st.action, st.observation, 1.0 - (st.emb <=> %s::vector) AS sim,
                       s.success, s.n_steps, s.final_score
                FROM step st
                JOIN session s ON s.id = st.session_id
                JOIN task t ON t.id = s.task_id
                WHERE t.env = %s AND t.split = 'train' AND t.held_out = FALSE AND (%s::int IS NULL OR t.id <> %s::int)
                ORDER BY st.emb <=> %s::vector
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
                    steps=[{"action": r[2], "observation": r[3]}],
                )
                for r in rows
                if float(r[4]) >= vthr
            ]

    def join_fk_to_sessions(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        if not items:
            return []
        task_ids = sorted({it.task_id for it in items})
        score_by_task: dict[int, float] = {}
        for it in items:
            score_by_task[it.task_id] = max(
                score_by_task.get(it.task_id, -1e9), it.score
            )
        with self._connect() as conn, conn.cursor() as cur:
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
        out = []
        for r in rows:
            sid, tid = int(r[0]), int(r[1])
            out.append(
                TrajectoryItem(
                    item_id=sid,
                    item_type="session",
                    task_id=tid,
                    score=score_by_task.get(tid, 0.0),
                    success=bool(r[2]),
                    n_steps=int(r[3] or 0),
                    final_score=float(r[4] or 0.0),
                    text=str(r[5] or r[6] or ""),
                    summary=str(r[5] or ""),
                    steps=[],
                )
            )
        out.sort(key=lambda x: -x.score)
        return out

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
        frontier = list(seeds)
        with self._connect() as conn, conn.cursor() as cur:
            for _ in range(depth):
                if mode == "beam":
                    frontier = sorted(frontier, key=lambda x: -x.score)[:width]
                ids = [it.item_id for it in frontier]
                if not ids:
                    break
                if direction == "backward":
                    sql = "SELECT dst, src, weight FROM edge_prop WHERE dst = ANY(%s) ORDER BY weight DESC LIMIT %s"
                else:
                    sql = "SELECT src, dst, weight FROM edge_prop WHERE src = ANY(%s) ORDER BY weight DESC LIMIT %s"
                cur.execute(sql, (ids, len(ids) * fanout))
                nbrs = cur.fetchall()
                next_ids = [int(r[1]) for r in nbrs if int(r[1]) not in seen]
                if not next_ids:
                    break
                cur.execute(
                    """
                    SELECT s.id, s.task_id, s.success, s.n_steps, s.final_score, s.summary
                    FROM session s
                    JOIN task t ON t.id = s.task_id
                    WHERE s.id = ANY(%s) AND t.split = 'train' AND t.held_out = FALSE
                    """,
                    (next_ids,),
                )
                fetched = cur.fetchall()
                weight_map = {int(r[1]): float(r[2] or 0.5) for r in nbrs}
                next_frontier = []
                for r in fetched:
                    sid = int(r[0])
                    if sid in seen:
                        continue
                    item = TrajectoryItem(
                        item_id=sid,
                        item_type="session",
                        task_id=int(r[1]),
                        score=weight_map.get(sid, 0.5),
                        success=bool(r[2]),
                        n_steps=int(r[3] or 0),
                        final_score=float(r[4] or 0.0),
                        text=str(r[5] or ""),
                        summary=str(r[5] or ""),
                        steps=[],
                    )
                    seen[sid] = item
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
            self.by_task.setdefault(s.task_id, []).append(s)
        self.adjacency = adjacency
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
                )
            )
            if len(out) >= top_n:
                break
        return out

    def join_fk_to_sessions(self, items: list[TrajectoryItem]) -> list[TrajectoryItem]:
        seen: dict[int, TrajectoryItem] = {}
        for it in items:
            for s in self.by_task.get(it.task_id, ()):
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
                )
        return sorted(seen.values(), key=lambda x: -x.score)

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
        seen = {s.item_id: s for s in seeds}
        q: deque[tuple[TrajectoryItem, int]] = deque((s, 0) for s in seeds)
        while q:
            cur, d = q.popleft()
            if d >= depth:
                continue
            nbrs = sorted(self.adjacency.get(cur.item_id, ()), key=lambda x: -x[1])[
                :fanout
            ]
            if mode == "beam":
                nbrs = nbrs[:width]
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
                )
                seen[nid] = cand
                q.append((cand, d + 1))
        return sorted(seen.values(), key=lambda x: -x.score)
