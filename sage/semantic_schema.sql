-- Semantic Graph Schema — SAGE RecMemory Extension
-- Stores atomic facts as isolated vectors for high-fidelity retrieval.
-- Tables: facts, fact_embeddings, fact_episodes, subconscious_buffer

CREATE TABLE IF NOT EXISTS facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    subject         TEXT NOT NULL,          -- e.g. "User"
    predicate       TEXT NOT NULL,          -- e.g. "is_allergic_to"
    object          TEXT NOT NULL,          -- e.g. "peanuts"
    confidence      REAL DEFAULT 0.8,
    source          TEXT DEFAULT 'conversation',
    extracted_at    REAL DEFAULT (unixepoch()),
    extracted_from_session TEXT,            -- session_id where found
    access_count    INTEGER DEFAULT 0,      -- for decay
    last_accessed   REAL,                   -- for decay
    status          TEXT DEFAULT 'isolated' CHECK(status IN ('isolated','absorbed','pruned')),
    -- isolated: never absorbed into an episode
    -- absorbed: bridged into episode_facts
    -- pruned: stale, low relevance
    UNIQUE(subject, predicate, object)
);

CREATE TABLE IF NOT EXISTS fact_embeddings (
    fact_id         INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
    embedding       BLOB NOT NULL,          -- dense vector (e.g. 384-d float32 for all-MiniLM-L6-v2)
    model_name      TEXT NOT NULL,          -- e.g. "all-MiniLM-L6-v2"
    created_at      REAL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS fact_episodes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id         INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    episode_id      INTEGER NOT NULL,         -- references episodic_graph.episodes.id
    absorbed_at     REAL DEFAULT (unixepoch()),
    UNIQUE(fact_id, episode_id)
);

-- Subconscious buffer: raw interactions before semantic extraction
-- These are the "raw vectors" that accumulate density until theta triggers
CREATE TABLE IF NOT EXISTS subconscious_buffer (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_text        TEXT NOT NULL,          -- original user+assistant turn text
    embedding       BLOB,                   -- dense vector for density detection
    model_name      TEXT,                   -- embedding model used
    cluster_hint    TEXT,                   -- temporary cluster assignment (topic label)
    similarity_score REAL,                  -- max cosine sim to existing clusters
    status          TEXT DEFAULT 'pending' CHECK(status IN ('pending','processed','ignored')),
    created_at      REAL DEFAULT (unixepoch()),
    session_id      TEXT                    -- for traceability
);

CREATE INDEX IF NOT EXISTS idx_facts_spo ON facts(subject, predicate, object);
CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(status);
CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source);
CREATE INDEX IF NOT EXISTS idx_facts_accessed ON facts(last_accessed DESC);
CREATE INDEX IF NOT EXISTS idx_fact_embeddings_model ON fact_embeddings(model_name);
CREATE INDEX IF NOT EXISTS idx_subconscious_status ON subconscious_buffer(status);
CREATE INDEX IF NOT EXISTS idx_subconscious_cluster ON subconscious_buffer(cluster_hint);
CREATE INDEX IF NOT EXISTS idx_subconscious_created ON subconscious_buffer(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_fact_episodes_fact ON fact_episodes(fact_id);
CREATE INDEX IF NOT EXISTS idx_fact_episodes_episode ON fact_episodes(episode_id);
