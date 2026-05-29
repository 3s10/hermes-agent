-- SAGE Phase 1 — SQLite graph schema
-- Tables: nodes (entities), edges (relations), feedback (retrieval failures), sessions (conversation context)

CREATE TABLE IF NOT EXISTS nodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL,              -- human-readable name
    kind        TEXT NOT NULL,              -- e.g. 'project', 'person', 'concept', 'bugfix', 'preference'
    source      TEXT,                       -- origin: 'memory', 'conversation', 'file', 'config'
    created_at  REAL DEFAULT (unixepoch()),
    updated_at  REAL DEFAULT (unixepoch()),
    UNIQUE(label, kind)
);

CREATE TABLE IF NOT EXISTS edges (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id   INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target_id   INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation    TEXT NOT NULL,              -- e.g. 'uses', 'fixes', 'related_to', 'deploys_to', 'prefers'
    weight      REAL DEFAULT 1.0,           -- learned importance (boosted by feedback)
    confidence  REAL DEFAULT 0.8,           -- extraction confidence
    evidence    TEXT,                       -- original text justifying this edge
    created_at  REAL DEFAULT (unixepoch()),
    updated_at  REAL DEFAULT (unixepoch()),
    UNIQUE(source_id, target_id, relation)
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    query           TEXT NOT NULL,          -- what the user asked
    missing_node_id INTEGER REFERENCES nodes(id),
    missing_edge_id INTEGER REFERENCES edges(id),
    context         TEXT,                   -- conversation context at time of miss
    score_before    REAL,                   -- edge weight before boost
    score_after     REAL,                   -- edge weight after boost
    processed       INTEGER DEFAULT 0,      -- 0 = pending, 1 = processed
    created_at      REAL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL UNIQUE,     -- UUID or timestamp
    started_at  REAL DEFAULT (unixepoch()),
    ended_at    REAL,
    summary     TEXT                        -- brief summary for quick lookup
);

-- Indices for read-heavy workloads
CREATE INDEX IF NOT EXISTS idx_nodes_label     ON nodes(label);
CREATE INDEX IF NOT EXISTS idx_nodes_kind      ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_updated   ON nodes(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_edges_src       ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_tgt       ON edges(target_id);
CREATE INDEX IF NOT EXISTS idx_edges_weight    ON edges(weight DESC);
CREATE INDEX IF NOT EXISTS idx_edges_rel       ON edges(relation);
CREATE INDEX IF NOT EXISTS idx_feedback_processed ON feedback(processed);
