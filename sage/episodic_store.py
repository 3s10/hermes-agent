#!/usr/bin/env python3
"""Episodic graph store for SAGE RecMemory.

Stores narrative episodes triggered by semantic density thresholds.
Operates as a standalone SQLite DB alongside the existing SAGE graph.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

_EPISODIC_SCHEMA = Path(__file__).with_name("episodic_schema.sql")


def _db_path(profile: str | None = None) -> Path:
    profile = profile or os.getenv("SAGE_PROFILE", "default")
    base = Path(os.path.expanduser("~/.hermes/sage"))
    if profile != "default":
        base = base / "profiles" / profile
    base.mkdir(parents=True, exist_ok=True)
    return base / "episodic_graph.db"


class EpisodicStore:
    """CRUD for episodic narratives."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else _db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self) -> None:
        if not _EPISODIC_SCHEMA.exists():
            raise FileNotFoundError(f"Episodic schema not found: {_EPISODIC_SCHEMA}")
        sql = _EPISODIC_SCHEMA.read_text()
        with self._connect() as conn:
            conn.executescript(sql)
            conn.commit()

    # ── Cluster CRUD ────────────────────────────────────────────────
    def create_cluster(self, topic: str, centroid_vector: bytes | None = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO clusters(topic, centroid_vector) VALUES (?, ?) RETURNING id",
                (topic, centroid_vector),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0]

    def get_cluster(self, cluster_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM clusters WHERE id = ?", (cluster_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def find_cluster_by_topic(self, topic: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM clusters WHERE topic = ?", (topic,))
            row = cur.fetchone()
            return dict(row) if row else None

    def update_cluster_count(self, cluster_id: int, delta: int = 1) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE clusters SET item_count = item_count + ?, updated_at = unixepoch() WHERE id = ?",
                (delta, cluster_id),
            )
            conn.commit()

    def resolve_cluster(self, cluster_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE clusters SET status = 'resolved', resolved_at = unixepoch(), updated_at = unixepoch() WHERE id = ?",
                (cluster_id,),
            )
            conn.commit()

    def list_active_clusters(self, min_count: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM clusters WHERE status IN ('forming','active') AND item_count >= ? ORDER BY item_count DESC",
                (min_count,),
            )
            return [dict(r) for r in cur.fetchall()]

    # ── Episode CRUD ────────────────────────────────────────────────
    def create_episode(
        self,
        cluster_id: int,
        summary: str,
        topic: str,
        confidence: float = 0.8,
        theta_sim: float = 0.7,
        theta_count: int = 5,
        source_session: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO episodes(cluster_id, summary, topic, confidence, theta_sim, theta_count, source_session)
                   VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                (cluster_id, summary, topic, confidence, theta_sim, theta_count, source_session),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0]

    def get_episode(self, episode_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def search_episodes(self, topic_query: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM episodes WHERE topic LIKE ? OR summary LIKE ? ORDER BY triggered_at DESC LIMIT ?",
                (f"%{topic_query}%", f"%{topic_query}%", limit),
            )
            return [dict(r) for r in cur.fetchall()]

    def list_recent_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM episodes WHERE status = 'active' ORDER BY triggered_at DESC LIMIT ?",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def increment_episode_access(self, episode_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE episodes SET access_count = access_count + 1, last_accessed = unixepoch() WHERE id = ?",
                (episode_id,),
            )
            conn.commit()

    # ── Episode-Facts Bridge ─────────────────────────────────────────
    def link_fact(self, episode_id: int, semantic_fact_id: int) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO episode_facts(episode_id, semantic_fact_id) VALUES (?, ?) RETURNING id",
                (episode_id, semantic_fact_id),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0] if row else 0

    def get_episode_facts(self, episode_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM episode_facts WHERE episode_id = ?",
                (episode_id,),
            )
            return [dict(r) for r in cur.fetchall()]

    # ── Statistics ───────────────────────────────────────────────────
    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            episode_count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            cluster_count = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
            active_count = conn.execute(
                "SELECT COUNT(*) FROM clusters WHERE status IN ('forming','active')"
            ).fetchone()[0]
            return {
                "episodes": episode_count,
                "clusters": cluster_count,
                "active_clusters": active_count,
                "db_path": str(self.db_path),
            }
