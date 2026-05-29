-- Episodic Graph Schema — SAGE RecMemory Extension
-- Stores narrative summaries (episodes) triggered by semantic density thresholds.
-- Tables: episodes, episode_facts, clusters

CREATE TABLE IF NOT EXISTS episodes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id      INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
    summary         TEXT NOT NULL,          -- LLM-compacted narrative
    topic           TEXT NOT NULL,          -- dominant topic label
    confidence      REAL DEFAULT 0.8,       -- LLM extraction confidence
    theta_sim       REAL DEFAULT 0.7,       -- similarity threshold at trigger time
    theta_count     INTEGER DEFAULT 5,      -- count threshold at trigger time
    triggered_at    REAL DEFAULT (unixepoch()),
    source_session  TEXT,                   -- originating session_id
    status          TEXT DEFAULT 'active' CHECK(status IN ('active','archived','merged')),
    access_count    INTEGER DEFAULT 0,      -- retrieval frequency for decay
    last_accessed   REAL                    -- for decay ordering
);

CREATE TABLE IF NOT EXISTS episode_facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id      INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    semantic_fact_id INTEGER NOT NULL,       -- references semantic_store.facts.id
    UNIQUE(episode_id, semantic_fact_id)
);

CREATE TABLE IF NOT EXISTS clusters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    topic           TEXT NOT NULL UNIQUE,   -- cluster centroid label
    centroid_vector BLOB,                   -- average embedding (optional, for fast matching)
    item_count      INTEGER DEFAULT 0,      -- current items in subconscious buffer for this cluster
    status          TEXT DEFAULT 'forming' CHECK(status IN ('forming','active','resolved','archived')),
    created_at      REAL DEFAULT (unixepoch()),
    updated_at      REAL DEFAULT (unixepoch()),
    resolved_at     REAL                    -- when episode was compacted
);

CREATE INDEX IF NOT EXISTS idx_episodes_cluster ON episodes(cluster_id);
CREATE INDEX IF NOT EXISTS idx_episodes_topic ON episodes(topic);
CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
CREATE INDEX IF NOT EXISTS idx_episodes_triggered ON episodes(triggered_at DESC);
CREATE INDEX IF NOT EXISTS idx_clusters_status ON clusters(status);
CREATE INDEX IF NOT EXISTS idx_clusters_topic ON clusters(topic);
CREATE INDEX IF NOT EXISTS idx_episode_facts_episode ON episode_facts(episode_id);
