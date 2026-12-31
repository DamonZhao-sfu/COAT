CREATE EXTENSION IF NOT EXISTS vector;
-- Optional TriDB native graph storage extensions (loaded when installed on PostgreSQL 16):
-- CREATE EXTENSION IF NOT EXISTS graph_store_am;

CREATE TABLE IF NOT EXISTS task (
    id INTEGER PRIMARY KEY,
    key TEXT UNIQUE NOT NULL,
    env TEXT NOT NULL,
    split TEXT CHECK (split IN ('train', 'dev', 'test')),
    task_type TEXT,
    topic TEXT,
    object TEXT,
    mrecep TEXT,
    recep TEXT,
    scene TEXT,
    room TEXT,
    variation INTEGER,
    description TEXT,
    initial_observation TEXT,
    gold_len INTEGER,
    agenteval_item TEXT,
    held_out BOOLEAN NOT NULL DEFAULT FALSE,
    vid BIGINT,
    emb vector(1024),
    emb_ivf vector(1024)
);

CREATE TABLE IF NOT EXISTS hub (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    vid BIGINT,
    UNIQUE (kind, name)
);

CREATE TABLE IF NOT EXISTS session (
    id INTEGER PRIMARY KEY,
    key TEXT UNIQUE NOT NULL,
    task_id INTEGER NOT NULL REFERENCES task(id),
    source TEXT NOT NULL,
    model TEXT,
    item_id TEXT,
    n_steps INTEGER NOT NULL,
    success BOOLEAN,
    final_score DOUBLE PRECISION,
    initial_observation TEXT,
    summary TEXT,
    vid BIGINT,
    emb vector(1024),
    emb_ivf vector(1024)
);

CREATE TABLE IF NOT EXISTS step (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES session(id),
    ord INTEGER NOT NULL,
    thought TEXT,
    action TEXT,
    verb TEXT,
    observation TEXT,
    score DOUBLE PRECISION,
    vid BIGINT,
    emb vector(1024),
    emb_ivf vector(1024),
    UNIQUE (session_id, ord)
);

CREATE TABLE IF NOT EXISTS edge_prop (
    src INTEGER NOT NULL,
    dst INTEGER NOT NULL,
    edge_type INTEGER NOT NULL,
    ordinal INTEGER,
    weight DOUBLE PRECISION,
    provenance TEXT,
    PRIMARY KEY (src, dst, edge_type)
);

CREATE TABLE IF NOT EXISTS load_meta (
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    info JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS session_task_idx ON session (task_id);
CREATE INDEX IF NOT EXISTS step_session_idx ON step (session_id, ord);
CREATE INDEX IF NOT EXISTS task_env_type_idx ON task (env, task_type);
CREATE INDEX IF NOT EXISTS task_env_split_idx ON task (env, split, held_out);
CREATE INDEX IF NOT EXISTS edge_prop_dst_idx ON edge_prop (dst, edge_type);
CREATE INDEX IF NOT EXISTS task_hnsw_idx ON task USING hnsw (emb vector_cosine_ops);
CREATE INDEX IF NOT EXISTS session_hnsw_idx ON session USING hnsw (emb vector_cosine_ops);
CREATE INDEX IF NOT EXISTS step_hnsw_idx ON step USING hnsw (emb vector_cosine_ops);
-- IVFFlat indexes (task_ivf_idx, session_ivf_idx, step_ivf_idx) are built/reindexed
-- in coat/data/prepare.py AFTER bulk data insertion so k-means centroids reflect real rows.
