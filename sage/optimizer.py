#!/usr/bin/env python3
"""Background optimizer for SAGE graph memory.

Runs periodically (via systemd timer or cron) to:
  1. Process pending feedback (boost edge weights)
  2. Decay edge weights slightly (prevents runaway inflation)
  3. Normalize weights (cap at MAX_WEIGHT)
  4. Prune stale nodes (untouched for N days with weak edges)
  5. Compute structural stats (hub detection, bridge edges, coverage)
  6. Write stats.json for monitoring

Inspired by SAGE's offline optimization: heavy computation is shifted
to background so online retrieval stays fast.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from config import (
    DB_PATH,
    SCHEMA_PATH,
    STATS_PATH,
    WEIGHT_BOOST,
    MAX_WEIGHT,
    PRUNE_DAYS,
    MIN_WEIGHT_KEEP,
    DEFAULT_EDGE_WEIGHT,
)
from graph_store import GraphStore
from feedback import FeedbackLoop


class Optimizer:
    """Background graph optimizer."""

    def __init__(self, graph_store: GraphStore | None = None):
        self.store = graph_store or GraphStore()
        self.feedback = FeedbackLoop(self.store)

    # ── Weight decay ────────────────────────────────────────────────
    def decay_weights(self, factor: float = 0.99) -> int:
        """Apply uniform decay to all edge weights to prevent inflation.

        Returns number of edges affected.
        """
        with self.store._connect() as conn:
            cur = conn.execute(
                "UPDATE edges SET weight = MAX(weight * ?, ?), updated_at = unixepoch() "
                "WHERE weight > ?",
                (factor, DEFAULT_EDGE_WEIGHT, DEFAULT_EDGE_WEIGHT),
            )
            affected = cur.rowcount
            conn.commit()
            return affected

    # ── Normalization ───────────────────────────────────────────────
    def normalize_weights(self, cap: float | None = None) -> int:
        """Cap all edge weights at MAX_WEIGHT.

        Returns number of edges capped.
        """
        cap = cap if cap is not None else MAX_WEIGHT
        with self.store._connect() as conn:
            cur = conn.execute(
                "UPDATE edges SET weight = ?, updated_at = unixepoch() WHERE weight > ?",
                (cap, cap),
            )
            capped = cur.rowcount
            conn.commit()
            return capped

    # ── Structural analysis ─────────────────────────────────────────
    def compute_structural_stats(self) -> dict[str, Any]:
        """Compute graph topology metrics: hubs, bridges, density, coverage."""
        with self.store._connect() as conn:
            # Node and edge counts
            node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

            # Hub detection: nodes with degree > sqrt(total_nodes)
            hub_threshold = max(3, int(node_count ** 0.5))
            cur = conn.execute(
                """
                WITH node_degrees AS (
                    SELECT n.id, n.label, n.kind,
                           (SELECT COUNT(*) FROM edges WHERE source_id = n.id OR target_id = n.id) AS degree
                    FROM nodes n
                )
                SELECT * FROM node_degrees WHERE degree > ?
                ORDER BY degree DESC
                LIMIT 20
                """,
                (hub_threshold,),
            )
            hubs = [
                {"id": r["id"], "label": r["label"], "kind": r["kind"], "degree": r["degree"]}
                for r in cur.fetchall()
            ]

            # Bridge edges: edges whose endpoints share few common neighbors
            cur = conn.execute(
                """
                SELECT e.id, n1.label AS src, n2.label AS tgt, e.relation, e.weight
                FROM edges e
                JOIN nodes n1 ON e.source_id = n1.id
                JOIN nodes n2 ON e.target_id = n2.id
                WHERE e.weight > 1.5
                ORDER BY e.weight DESC
                LIMIT 50
                """
            )
            strong_edges = [
                {
                    "id": r["id"],
                    "source": r["src"],
                    "target": r["tgt"],
                    "relation": r["relation"],
                    "weight": round(r["weight"], 2),
                }
                for r in cur.fetchall()
            ]

            # Average weight
            avg_weight = conn.execute("SELECT AVG(weight) FROM edges").fetchone()[0] or 0.0

            # Nodes with no edges (orphans)
            orphan_count = conn.execute(
                """
                SELECT COUNT(*) FROM nodes
                WHERE id NOT IN (SELECT DISTINCT source_id FROM edges)
                  AND id NOT IN (SELECT DISTINCT target_id FROM edges)
                """
            ).fetchone()[0]

            # Kind distribution
            cur = conn.execute(
                "SELECT kind, COUNT(*) AS cnt FROM nodes GROUP BY kind ORDER BY cnt DESC"
            )
            kinds = {r["kind"]: r["cnt"] for r in cur.fetchall()}

        density = 0.0
        if node_count > 1:
            max_possible = node_count * (node_count - 1)
            density = edge_count / max_possible if max_possible > 0 else 0.0

        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "density": round(density, 6),
            "avg_edge_weight": round(avg_weight, 4),
            "orphan_count": orphan_count,
            "hub_threshold": hub_threshold,
            "hub_count": len(hubs),
            "top_hubs": hubs[:10],
            "strong_edge_count": len(strong_edges),
            "top_strong_edges": strong_edges[:10],
            "kind_distribution": kinds,
        }

    # ── Main run ────────────────────────────────────────────────────
    def run(self) -> dict[str, Any]:
        """Execute the full optimization pipeline.

        Returns stats dict suitable for JSON serialization.
        """
        stats: dict[str, Any] = {"timestamp": None, "steps": {}}

        # Step 1: Process pending feedback
        fb_result = self.feedback.process_pending(boost=WEIGHT_BOOST)
        stats["steps"]["feedback"] = fb_result

        # Step 2: Decay weights
        decayed = self.decay_weights(factor=0.99)
        stats["steps"]["decay"] = {"edges_decayed": decayed, "factor": 0.99}

        # Step 3: Normalize (cap)
        capped = self.normalize_weights(cap=MAX_WEIGHT)
        stats["steps"]["normalize"] = {"edges_capped": capped, "cap": MAX_WEIGHT}

        # Step 4: Prune stale
        pruned = self.store.prune_stale(days=PRUNE_DAYS)
        stats["steps"]["prune"] = {"nodes_pruned": pruned, "days": PRUNE_DAYS}

        # Step 5: Structural stats
        structural = self.compute_structural_stats()
        stats["steps"]["structural"] = structural

        # Step 6: Basic graph stats
        graph_stats = self.store.stats()
        stats["graph"] = graph_stats

        # Timestamp
        import time
        stats["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        return stats

    def run_and_save(self) -> dict[str, Any]:
        """Run optimization and write stats to JSON file."""
        stats = self.run()
        STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        return stats


def main():
    """CLI entry point for systemd/cron invocation."""
    print("[sage-optimizer] Starting optimization run...", file=sys.stderr)
    opt = Optimizer()
    stats = opt.run_and_save()
    print(json.dumps(stats, ensure_ascii=False))
    print("[sage-optimizer] Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
