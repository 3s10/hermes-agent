#!/usr/bin/env python3
"""Migration tool: export/import SAGE graph for GPU server transfer.

Usage:
    python migrate.py export [snapshot.json]
    python migrate.py import [snapshot.json]

Export produces a JSON snapshot of the full graph.
Import merges the snapshot into the current database with conflict resolution.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from config import DB_PATH
from graph_store import GraphStore


def export_graph(db_path: str | Path | None = None, snapshot_path: str | Path | None = None) -> Path:
    """Export the full graph to a JSON snapshot file.

    Returns the path to the snapshot file.
    """
    db = GraphStore(db_path)
    data = db.export_graph()

    out = Path(snapshot_path) if snapshot_path else Path(DB_PATH).with_suffix(".json")
    out = out.resolve()
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(f"Exported {data['nodes'].__len__()} nodes, {data['edges'].__len__()} edges, "
          f"{data['feedback'].__len__()} feedback entries to {out}")
    return out


def import_graph(db_path: str | Path | None = None, snapshot_path: str | Path | None = None) -> dict[str, int]:
    """Import a JSON snapshot into the graph database with merge semantics.

    Conflict resolution:
      - Nodes: same (label, kind) → keep existing (no overwrite)
      - Edges: same (source_id, target_id, relation) → weight = max(existing, imported)
      - Feedback: always append (new entries)

    Returns summary counts.
    """
    db = GraphStore(db_path)
    snap = Path(snapshot_path)
    if not snap.exists():
        raise FileNotFoundError(f"Snapshot not found: {snap}")

    data = json.loads(snap.read_text())
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    feedback_entries = data.get("feedback", [])

    imported_nodes = 0
    merged_nodes = 0
    imported_edges = 0
    merged_edges = 0
    imported_feedback = 0

    # Import nodes
    for n in nodes:
        try:
            nid = db.upsert_node(n["label"], n["kind"], source=n.get("source", "migrated"))
            # Check if this was a fresh insert or existing
            existing = db.get_node(nid)
            if existing and existing.get("created_at") == n.get("created_at"):
                imported_nodes += 1
            else:
                merged_nodes += 1
        except Exception as exc:
            print(f"Warning: failed to import node {n}: {exc}")

    # Build a label→id map for edge resolution
    label_kind_map: dict[tuple[str, str], int] = {}
    for n in db.search_nodes("", limit=10000):
        label_kind_map[(n["label"], n["kind"])] = n["id"]

    # Import edges
    for e in edges:
        try:
            # Resolve source/target by label+kind from the snapshot
            # (snapshot contains full node data, but we need to match to current DB IDs)
            src_label = src_kind = tgt_label = tgt_kind = None
            # Find source node info from the nodes list
            for n in nodes:
                if n["id"] == e["source_id"]:
                    src_label, src_kind = n["label"], n["kind"]
                if n["id"] == e["target_id"]:
                    tgt_label, tgt_kind = n["label"], n["kind"]

            if not (src_label and tgt_label):
                continue

            sid = label_kind_map.get((src_label, src_kind))
            tid = label_kind_map.get((tgt_label, tgt_kind))
            if not sid or not tid:
                continue

            # Get current weight if edge exists
            import sqlite3
            with db._connect() as conn:
                cur = conn.execute(
                    "SELECT id, weight FROM edges WHERE source_id = ? AND target_id = ? AND relation = ?",
                    (sid, tid, e["relation"]),
                )
                existing = cur.fetchone()
                if existing:
                    # Merge: take max weight
                    new_weight = max(existing["weight"], e.get("weight", 1.0))
                    conn.execute(
                        "UPDATE edges SET weight = ?, confidence = ?, evidence = ?, updated_at = unixepoch() WHERE id = ?",
                        (new_weight, e.get("confidence", 0.8), e.get("evidence", ""), existing["id"]),
                    )
                    merged_edges += 1
                else:
                    conn.execute(
                        "INSERT INTO edges(source_id, target_id, relation, weight, confidence, evidence, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, unixepoch(), unixepoch())",
                        (sid, tid, e["relation"], e.get("weight", 1.0), e.get("confidence", 0.8), e.get("evidence", "")),
                    )
                    imported_edges += 1
                conn.commit()
        except Exception as exc:
            print(f"Warning: failed to import edge {e}: {exc}")

    # Import feedback
    for f in feedback_entries:
        try:
            db.log_feedback(
                query=f.get("query", ""),
                missing_node_id=None,
                missing_edge_id=None,
                context=f.get("context", ""),
            )
            imported_feedback += 1
        except Exception as exc:
            print(f"Warning: failed to import feedback {f}: {exc}")

    summary = {
        "imported_nodes": imported_nodes,
        "merged_nodes": merged_nodes,
        "imported_edges": imported_edges,
        "merged_edges": merged_edges,
        "imported_feedback": imported_feedback,
    }
    print(f"Import complete: {summary}")
    return summary


def main():
    if len(sys.argv) < 2:
        print("Usage: python migrate.py export [snapshot.json]")
        print("       python migrate.py import [snapshot.json]")
        sys.exit(1)

    action = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else None

    if action == "export":
        export_graph(snapshot_path=path)
    elif action == "import":
        import_graph(snapshot_path=path)
    else:
        print(f"Unknown action: {action}")
        sys.exit(1)


if __name__ == "__main__":
    main()
