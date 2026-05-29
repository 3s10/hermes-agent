#!/usr/bin/env python3
"""Feedback loop: log retrieval failures and boost edge weights.

This is the "self-evolving" mechanism of SAGE. When the reader fails to
retrieve the correct context for a query, the failure is logged and
processed to strengthen the edges that would have helped.

Inspired by SAGE's coupled system: reader failure becomes the reward
signal that updates the graph topology.
"""

from __future__ import annotations

import math
from typing import Any

from config import WEIGHT_BOOST, MAX_WEIGHT, MIN_WEIGHT_KEEP
from graph_store import GraphStore


class FeedbackLoop:
    """Log misses and use them to strengthen the graph."""

    def __init__(self, graph_store: GraphStore | None = None):
        self.store = graph_store or GraphStore()

    # ── Logging misses ──────────────────────────────────────────────
    def log_miss(
        self,
        query: str,
        context: str | None = None,
        expected_node_label: str | None = None,
        expected_subject: str | None = None,
        expected_relation: str | None = None,
        expected_object: str | None = None,
    ) -> int:
        """Log a retrieval failure.

        Two modes:
          1. By expected_node_label — the reader should have returned this node
          2. By expected_subject/relation/object — the specific edge was missing

        Returns the feedback row id.
        """
        missing_node_id = None
        missing_edge_id = None

        # Resolve expected_node_label to node_id
        if expected_node_label:
            matches = self.store.search_nodes(expected_node_label, limit=1)
            if matches:
                missing_node_id = matches[0]["id"]

        # Resolve expected edge to edge_id
        if expected_subject and expected_relation and expected_object:
            subj = self.store.search_nodes(expected_subject, limit=1)
            obj = self.store.search_nodes(expected_object, limit=1)
            if subj and obj:
                sid, oid = subj[0]["id"], obj[0]["id"]
                import sqlite3
                with self.store._connect() as conn:
                    cur = conn.execute(
                        "SELECT id FROM edges WHERE source_id = ? AND target_id = ? AND relation = ?",
                        (sid, oid, expected_relation),
                    )
                    row = cur.fetchone()
                    if row:
                        missing_edge_id = row["id"]

        return self.store.log_feedback(
            query=query,
            missing_node_id=missing_node_id,
            missing_edge_id=missing_edge_id,
            context=context,
        )

    def log_miss_by_node(self, query: str, node_label: str, context: str | None = None) -> int:
        """Convenience: log a miss where a specific node should have been retrieved."""
        return self.log_miss(query, context, expected_node_label=node_label)

    def log_miss_by_edge(
        self,
        query: str,
        subject: str,
        relation: str,
        object: str,
        context: str | None = None,
    ) -> int:
        """Convenience: log a miss where a specific edge was needed."""
        return self.log_miss(
            query, context,
            expected_subject=subject,
            expected_relation=relation,
            expected_object=object,
        )

    # ── Processing feedback ─────────────────────────────────────────
    def process_pending(self, boost: float | None = None) -> dict[str, Any]:
        """Process all unprocessed feedback entries.

        For each entry with a missing_edge_id:
          1. Get current edge weight (score_before)
          2. Apply boost (dampened for high-degree edges, amplified for bridges)
          3. Update edge weight (capped at MAX_WEIGHT)
          4. Mark feedback as processed

        Returns summary dict with counts.
        """
        boost = boost if boost is not None else WEIGHT_BOOST
        pending = self.store.get_pending_feedback()

        processed = 0
        skipped = 0
        boosted_edges: list[dict[str, Any]] = []

        import sqlite3
        with self.store._connect() as conn:
            for entry in pending:
                edge_id = entry.get("missing_edge_id")
                if not edge_id:
                    skipped += 1
                    continue

                # Get current edge state
                cur = conn.execute("SELECT * FROM edges WHERE id = ?", (edge_id,))
                edge = cur.fetchone()
                if not edge:
                    skipped += 1
                    continue

                score_before = edge["weight"]

                # Hub dampening: if edge connects a high-degree node, reduce boost
                dampening = self._compute_edge_dampening(conn, edge["source_id"], edge["target_id"])
                adjusted_boost = boost * dampening

                # Bridge bonus: if this edge connects otherwise disconnected subgraphs, boost more
                bridge_bonus = self._compute_bridge_bonus(conn, edge["source_id"], edge["target_id"])
                adjusted_boost *= bridge_bonus

                score_after = min(score_before + adjusted_boost, MAX_WEIGHT)

                # Apply update
                conn.execute(
                    "UPDATE edges SET weight = ?, updated_at = unixepoch() WHERE id = ?",
                    (score_after, edge_id),
                )

                # Mark feedback processed
                conn.execute(
                    "UPDATE feedback SET processed = 1, score_before = ?, score_after = ? WHERE id = ?",
                    (score_before, score_after, entry["id"]),
                )

                processed += 1
                boosted_edges.append(
                    {
                        "feedback_id": entry["id"],
                        "edge_id": edge_id,
                        "score_before": round(score_before, 4),
                        "score_after": round(score_after, 4),
                        "boost": round(adjusted_boost, 4),
                        "dampening": round(dampening, 4),
                        "bridge_bonus": round(bridge_bonus, 4),
                    }
                )

            conn.commit()

        return {
            "processed": processed,
            "skipped": skipped,
            "total_pending": len(pending),
            "boosted_edges": boosted_edges,
        }

    def _compute_edge_dampening(
        self, conn: sqlite3.Connection, source_id: int, target_id: int
    ) -> float:
        """Reduce boost for edges connected to high-degree nodes (hub dampening)."""
        cur = conn.execute(
            """
            SELECT COUNT(*) FROM edges WHERE source_id = ? OR target_id = ?
            UNION ALL
            SELECT COUNT(*) FROM edges WHERE source_id = ? OR target_id = ?
            """,
            (source_id, source_id, target_id, target_id),
        )
        src_deg = cur.fetchone()[0]
        tgt_deg = cur.fetchone()[0]
        max_deg = max(src_deg, tgt_deg)
        # Mild dampening: 1.0 at degree 1, ~0.5 at degree 20
        return 1.0 / max(1.0, (max_deg / 5.0) ** 0.3)

    def _compute_bridge_bonus(
        self, conn: sqlite3.Connection, source_id: int, target_id: int
    ) -> float:
        """Boost edges that connect otherwise disconnected subgraphs.

        Computes the number of shared neighbors between source and target.
        Fewer shared neighbors = more of a bridge = higher bonus.
        """
        cur = conn.execute(
            """
            SELECT COUNT(DISTINCT neighbor)
            FROM (
                SELECT target_id AS neighbor FROM edges WHERE source_id = ?
                UNION
                SELECT source_id AS neighbor FROM edges WHERE target_id = ?
            ) AS src_neighbors
            WHERE neighbor IN (
                SELECT target_id FROM edges WHERE source_id = ?
                UNION
                SELECT source_id FROM edges WHERE target_id = ?
            )
            """,
            (source_id, source_id, target_id, target_id),
        )
        shared = cur.fetchone()[0]
        # Bonus: 1.0 + up to 0.5 for low shared neighbors
        return 1.0 + max(0, 0.5 - shared * 0.1)

    # ── Batch / auto detection ──────────────────────────────────────
    def detect_miss_from_session(
        self,
        query: str,
        retrieved_nodes: list[dict[str, Any]],
        expected_labels: list[str],
    ) -> list[int]:
        """Compare what was retrieved vs what was expected. Log misses for gaps.

        Returns list of feedback ids created.
        """
        retrieved_labels = {n["label"] for n in retrieved_nodes}
        feedback_ids: list[int] = []
        for expected in expected_labels:
            if expected not in retrieved_labels:
                fid = self.log_miss_by_node(query, expected)
                feedback_ids.append(fid)
        return feedback_ids

    def get_stats(self) -> dict[str, Any]:
        """Quick stats on feedback state."""
        pending = self.store.get_pending_feedback()
        return {
            "pending_count": len(pending),
            "graph_stats": self.store.stats(),
        }
