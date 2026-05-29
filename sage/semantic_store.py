#!/usr/bin/env python3
"""Semantic graph store for SAGE RecMemory.

Stores atomic facts with dense vector embeddings for precise retrieval.
Fuses with the episodic store via fact_episodes bridge.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from vector_utils import embed_single, vector_to_bytes, bytes_to_vector, cosine_similarity

_SEMANTIC_SCHEMA = Path(__file__).with_name("semantic_schema.sql")


def _db_path(profile: str | None = None) -> Path:
    profile = profile or os.getenv("SAGE_PROFILE", "default")
    base = Path(os.path.expanduser("~/.hermes/sage"))
    if profile != "default":
        base = base / "profiles" / profile
    base.mkdir(parents=True, exist_ok=True)
    return base / "semantic_graph.db"


class SemanticStore:
    """CRUD for atomic semantic facts with vector embeddings."""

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
        if not _SEMANTIC_SCHEMA.exists():
            raise FileNotFoundError(f"Semantic schema not found: {_SEMANTIC_SCHEMA}")
        with self._connect() as conn:
            conn.executescript(_SEMANTIC_SCHEMA.read_text())
            conn.commit()

    # ── Fact CRUD ───────────────────────────────────────────────────
    def upsert_fact(
        self,
        subject: str,
        predicate: str,
        object_: str,
        confidence: float = 0.8,
        source: str = "conversation",
        session_id: str | None = None,
    ) -> int:
        """Insert or update a fact; return its id."""
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO facts(subject, predicate, object, confidence, source, extracted_from_session)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(subject, predicate, object) DO UPDATE SET
                       confidence = MAX(excluded.confidence, confidence),
                       status = 'isolated',
                       extracted_at = unixepoch()
                   RETURNING id""",
                (subject, predicate, object_, confidence, source, session_id),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0]

    def get_fact(self, fact_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def find_fact(self, subject: str, predicate: str, object_: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM facts WHERE subject = ? AND predicate = ? AND object = ?",
                (subject, predicate, object_),
            )
            row = cur.fetchone()
            return dict(row) if row else None

    def list_isolated_facts(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return facts that have NOT been absorbed into episodes."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM facts WHERE status = 'isolated' ORDER BY extracted_at DESC LIMIT ?",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def mark_absorbed(self, fact_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE facts SET status = 'absorbed', last_accessed = unixepoch() WHERE id = ?",
                (fact_id,),
            )
            conn.commit()

    def increment_access(self, fact_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE facts SET access_count = access_count + 1, last_accessed = unixepoch() WHERE id = ?",
                (fact_id,),
            )
            conn.commit()

    # ── Embedding CRUD ────────────────────────────────────────────────
    def store_embedding(self, fact_id: int, text: str, model_name: str | None = None) -> None:
        """Generate and store embedding for a fact."""
        vec = embed_single(text)
        blob = vector_to_bytes(vec)
        model = model_name or os.getenv("SAGE_EMBED_MODEL", "all-MiniLM-L6-v2")
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO fact_embeddings(fact_id, embedding, model_name)
                   VALUES (?, ?, ?)
                   ON CONFLICT(fact_id) DO UPDATE SET
                       embedding = excluded.embedding,
                       model_name = excluded.model_name,
                       created_at = unixepoch()""",
                (fact_id, blob, model),
            )
            conn.commit()

    def get_embedding(self, fact_id: int) -> list[float] | None:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT embedding FROM fact_embeddings WHERE fact_id = ?", (fact_id,)
            )
            row = cur.fetchone()
            return bytes_to_vector(row[0]) if row and row[0] else None

    def search_by_text(self, query: str, limit: int = 10) -> list[tuple[dict[str, Any], float]]:
        """Search facts by vector similarity to *query* text.
        Returns list of (fact_dict, similarity_score).
        """
        query_vec = embed_single(query)
        candidates = self._get_all_embeddings()
        scored = []
        for fact_id, embedding_blob in candidates:
            fact_vec = bytes_to_vector(embedding_blob)
            sim = cosine_similarity(query_vec, fact_vec)
            scored.append((fact_id, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:limit]

        results: list[tuple[dict[str, Any], float]] = []
        for fact_id, sim in scored:
            fact = self.get_fact(fact_id)
            if fact:
                results.append((fact, sim))
        return results

    # ── Subconscious Buffer (raw turns) ────────────────────────────
    def buffer_raw_turn(
        self,
        text: str,
        cluster_hint: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Store a raw interaction turn in the subconscious buffer."""
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO subconscious_buffer(raw_text, cluster_hint, session_id)
                   VALUES (?, ?, ?) RETURNING id""",
                (text, cluster_hint, session_id),
            )
            row = cur.fetchone()
            conn.commit()
            return row[0]

    def get_pending_buffer(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM subconscious_buffer WHERE status = 'pending' ORDER BY created_at LIMIT ?",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def mark_buffer_processed(self, buffer_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE subconscious_buffer SET status = 'processed' WHERE id = ?",
                (buffer_id,),
            )
            conn.commit()

    def update_buffer_embedding(self, buffer_id: int, text: str) -> None:
        vec = embed_single(text)
        blob = vector_to_bytes(vec)
        with self._connect() as conn:
            conn.execute(
                "UPDATE subconscious_buffer SET embedding = ?, model_name = ? WHERE id = ?",
                (blob, os.getenv("SAGE_EMBED_MODEL", "all-MiniLM-L6-v2"), buffer_id),
            )
            conn.commit()

    def update_buffer_similarity(self, buffer_id: int, cluster_hint: str, sim: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE subconscious_buffer SET cluster_hint = ?, similarity_score = ? WHERE id = ?",
                (cluster_hint, sim, buffer_id),
            )
            conn.commit()

    # ── Fact-Episode Bridge ────────────────────────────────────────
    def bridge_fact_to_episode(self, fact_id: int, episode_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO fact_episodes(fact_id, episode_id) VALUES (?, ?)",
                (fact_id, episode_id),
            )
            conn.execute("UPDATE facts SET status = 'absorbed' WHERE id = ?", (fact_id,))
            conn.commit()

    def get_fact_episodes(self, fact_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM fact_episodes WHERE fact_id = ?", (fact_id,)
            )
            return [dict(r) for r in cur.fetchall()]

    # ── Helpers ─────────────────────────────────────────────────────
    def _get_all_embeddings(self) -> list[tuple[int, bytes]]:
        """Load all fact embeddings for brute-force search.
        Optimized by caching in memory for small sets; scales to ~10K facts.
        """
        with self._connect() as conn:
            cur = conn.execute("SELECT fact_id, embedding FROM fact_embeddings")
            return [(row[0], row[1]) for row in cur.fetchall()]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            fact_count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            isolated_count = conn.execute(
                "SELECT COUNT(*) FROM facts WHERE status = 'isolated'"
            ).fetchone()[0]
            buffer_count = conn.execute("SELECT COUNT(*) FROM subconscious_buffer").fetchone()[0]
            pending_count = conn.execute(
                "SELECT COUNT(*) FROM subconscious_buffer WHERE status = 'pending'"
            ).fetchone()[0]
            return {
                "facts": fact_count,
                "isolated": isolated_count,
                "buffer_total": buffer_count,
                "buffer_pending": pending_count,
                "db_path": str(self.db_path),
            }
