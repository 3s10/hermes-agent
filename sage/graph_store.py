#!/usr/bin/env python3
"""SQLite-backed graph store for SAGE self-evolving memory.

Provides CRUD for entity nodes, relation edges, and retrieval-failure feedback.
Auto-initializes schema on first connect. All connections use context managers.
"""

from __future__ import annotations

import sqlite3
import os
from pathlib import Path
from typing import Any

from config import DB_PATH, SCHEMA_PATH, DEFAULT_EDGE_WEIGHT, PRUNE_DAYS, MIN_WEIGHT_KEEP


class GraphStore:
    """GraphStore(db_path) -> upsert nodes/edges, traverse, search, prune."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ── Connection helpers ──────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self) -> None:
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Schema file not found: {SCHEMA_PATH}")
        sql = SCHEMA_PATH.read_text()
        with self._connect() as conn:
            conn.executescript(sql)
            conn.commit()

    # ── Node CRUD ─────────────────────────────────────────────────
    def upsert_node(self, label: str, kind: str, source: str = "memory") -> int:
        """Insert or update a node; return its id."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO nodes(label, kind, source, updated_at)
                VALUES (?, ?, ?, unixepoch())
                ON CONFLICT(label, kind) DO UPDATE SET
                    updated_at = unixepoch()
                RETURNING id
                """,
                (label, kind, source),
            )
            row = cur.fetchone()
            conn.commit()
            return row["id"]

    def get_node(self, node_id: int) -> dict[str, Any] | None:
        """Fetch a single node by id."""
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def search_nodes(
        self, query: str, kind: str | None = None, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Substring search on label, optionally filtered by kind."""
        sql = "SELECT * FROM nodes WHERE label LIKE ?"
        params: list[Any] = [f"%{query}%"]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def list_nodes_by_kind(self, kind: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return all nodes of a given kind."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM nodes WHERE kind = ? ORDER BY updated_at DESC LIMIT ?",
                (kind, limit),
            )
            return [dict(r) for r in cur.fetchall()]

    # ── Edge CRUD ─────────────────────────────────────────────────
    def upsert_edge(
        self,
        source_id: int,
        target_id: int,
        relation: str,
        confidence: float = 0.8,
        evidence: str | None = None,
        weight: float | None = None,
    ) -> int:
        """Insert or update an edge; return its id.

        On conflict (same source, target, relation), weight gets a small
        increment and updated_at refreshes.
        """
        w = weight if weight is not None else DEFAULT_EDGE_WEIGHT
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO edges(source_id, target_id, relation, weight, confidence, evidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, unixepoch())
                ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
                    weight = weight + 0.1,
                    updated_at = unixepoch()
                RETURNING id
                """,
                (source_id, target_id, relation, w, confidence, evidence),
            )
            row = cur.fetchone()
            conn.commit()
            return row["id"]

    def get_edge(self, edge_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM edges WHERE id = ?", (edge_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def update_edge_weight(self, edge_id: int, delta: float) -> None:
        """Apply a delta to an edge's weight (capped at config.MAX_WEIGHT)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE edges SET weight = MIN(weight + ?, ?), updated_at = unixepoch() WHERE id = ?",
                (delta, 10.0, edge_id),
            )
            conn.commit()

    def set_edge_weight(self, source_id: int, target_id: int, relation: str, weight: float) -> bool:
        """Set edge weight directly by (source, target, relation). Returns True if updated."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE edges SET weight = ?, updated_at = unixepoch() WHERE source_id = ? AND target_id = ? AND relation = ?",
                (weight, source_id, target_id, relation),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_edge_by_nodes(self, source_id: int, target_id: int, relation: str) -> dict[str, Any] | None:
        """Lookup an edge by source/target/relation."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND relation = ?",
                (source_id, target_id, relation),
            )
            row = cur.fetchone()
            return dict(row) if row else None

    # ── Traversal ─────────────────────────────────────────────────
    def neighbors(
        self, node_id: int, hops: int = 1, limit: int = 100
    ) -> list[dict[str, Any]]:
        """BFS traversal returning target nodes with edge metadata.

        Each result dict contains node fields + 'depth', 'via_relation',
        'via_weight', 'via_confidence', 'via_evidence'.
        """
        results: list[dict[str, Any]] = []
        visited: set[int] = {node_id}
        frontier: list[tuple[int, int]] = [(node_id, 0)]

        with self._connect() as conn:
            while frontier:
                nid, depth = frontier.pop(0)
                if depth >= hops:
                    continue
                cur = conn.execute(
                    """
                    SELECT n.id, n.label, n.kind, n.source, n.created_at, n.updated_at,
                           e.id AS edge_id, e.relation, e.weight, e.confidence, e.evidence
                    FROM edges e
                    JOIN nodes n ON e.target_id = n.id
                    WHERE e.source_id = ?
                    ORDER BY e.weight DESC, e.confidence DESC
                    LIMIT ?
                    """,
                    (nid, limit),
                )
                for row in cur.fetchall():
                    target = {
                        "id": row["id"],
                        "label": row["label"],
                        "kind": row["kind"],
                        "source": row["source"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "depth": depth + 1,
                        "via_relation": row["relation"],
                        "via_weight": row["weight"],
                        "via_confidence": row["confidence"],
                        "via_evidence": row["evidence"],
                        "edge_id": row["edge_id"],
                    }
                    results.append(target)
                    if target["id"] not in visited:
                        visited.add(target["id"])
                        frontier.append((target["id"], depth + 1))
        return results

    def bidirectional_neighbors(
        self, node_id: int, hops: int = 1, limit: int = 100
    ) -> list[dict[str, Any]]:
        """BFS that traverses edges in BOTH directions (source->target and target->source)."""
        results: list[dict[str, Any]] = []
        visited: set[int] = {node_id}
        frontier: list[tuple[int, int]] = [(node_id, 0)]

        with self._connect() as conn:
            while frontier:
                nid, depth = frontier.pop(0)
                if depth >= hops:
                    continue
                # Outgoing edges (source_id = nid)
                cur = conn.execute(
                    """
                    SELECT n.id, n.label, n.kind, n.source, n.created_at, n.updated_at,
                           e.id AS edge_id, e.relation, e.weight, e.confidence, e.evidence,
                           'out' AS direction
                    FROM edges e
                    JOIN nodes n ON e.target_id = n.id
                    WHERE e.source_id = ?
                    ORDER BY e.weight DESC, e.confidence DESC
                    LIMIT ?
                    """,
                    (nid, limit),
                )
                for row in cur.fetchall():
                    target = {
                        "id": row["id"],
                        "label": row["label"],
                        "kind": row["kind"],
                        "source": row["source"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "depth": depth + 1,
                        "via_relation": row["relation"],
                        "via_weight": row["weight"],
                        "via_confidence": row["confidence"],
                        "via_evidence": row["evidence"],
                        "edge_id": row["edge_id"],
                        "direction": row["direction"],
                    }
                    results.append(target)
                    if target["id"] not in visited:
                        visited.add(target["id"])
                        frontier.append((target["id"], depth + 1))

                # Incoming edges (target_id = nid)
                cur = conn.execute(
                    """
                    SELECT n.id, n.label, n.kind, n.source, n.created_at, n.updated_at,
                           e.id AS edge_id, e.relation, e.weight, e.confidence, e.evidence,
                           'in' AS direction
                    FROM edges e
                    JOIN nodes n ON e.source_id = n.id
                    WHERE e.target_id = ?
                    ORDER BY e.weight DESC, e.confidence DESC
                    LIMIT ?
                    """,
                    (nid, limit),
                )
                for row in cur.fetchall():
                    target = {
                        "id": row["id"],
                        "label": row["label"],
                        "kind": row["kind"],
                        "source": row["source"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "depth": depth + 1,
                        "via_relation": row["relation"],
                        "via_weight": row["weight"],
                        "via_confidence": row["confidence"],
                        "via_evidence": row["evidence"],
                        "edge_id": row["edge_id"],
                        "direction": row["direction"],
                    }
                    results.append(target)
                    if target["id"] not in visited:
                        visited.add(target["id"])
                        frontier.append((target["id"], depth + 1))
        return results

    # ── Feedback ──────────────────────────────────────────────────
    def log_feedback(
        self,
        query: str,
        missing_node_id: int | None = None,
        missing_edge_id: int | None = None,
        context: str | None = None,
    ) -> int:
        """Log a retrieval miss. Returns feedback row id."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback(query, missing_node_id, missing_edge_id, context, created_at)
                VALUES (?, ?, ?, ?, unixepoch())
                RETURNING id
                """,
                (query, missing_node_id, missing_edge_id, context),
            )
            row = cur.fetchone()
            conn.commit()
            return row["id"]

    def get_pending_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return unprocessed feedback entries."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM feedback WHERE processed = 0 ORDER BY created_at LIMIT ?",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def mark_feedback_processed(self, feedback_id: int, score_before: float, score_after: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE feedback SET processed = 1, score_before = ?, score_after = ? WHERE id = ?",
                (score_before, score_after, feedback_id),
            )
            conn.commit()

    # ── Maintenance ───────────────────────────────────────────────
    def prune_stale(self, days: int = PRUNE_DAYS) -> int:
        """Remove nodes untouched for N days that also lack strong edges.
        Returns count of deleted nodes."""
        cutoff_seconds = days * 86400
        with self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM nodes
                WHERE updated_at < (unixepoch() - ?)
                  AND id NOT IN (
                      SELECT DISTINCT source_id FROM edges WHERE weight > ?
                      UNION
                      SELECT DISTINCT target_id FROM edges WHERE weight > ?
                  )
                RETURNING id
                """,
                (cutoff_seconds, MIN_WEIGHT_KEEP, MIN_WEIGHT_KEEP),
            )
            deleted = cur.fetchall()
            conn.commit()
            return len(deleted)

    def stats(self) -> dict[str, Any]:
        """Quick overview of graph size."""
        with self._connect() as conn:
            node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            feedback_count = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE processed = 0"
            ).fetchone()[0]
            total_weight = conn.execute("SELECT COALESCE(SUM(weight), 0) FROM edges").fetchone()[0]
            return {
                "nodes": node_count,
                "edges": edge_count,
                "pending_feedback": feedback_count,
                "total_weight": round(total_weight, 4),
            }

    def export_graph(self) -> dict[str, Any]:
        """Serialize the entire graph for migration."""
        with self._connect() as conn:
            nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes").fetchall()]
            edges = [dict(r) for r in conn.execute("SELECT * FROM edges").fetchall()]
            feedback = [dict(r) for r in conn.execute("SELECT * FROM feedback").fetchall()]
            return {"nodes": nodes, "edges": edges, "feedback": feedback}
