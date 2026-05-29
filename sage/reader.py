#!/usr/bin/env python3
"""Memory reader: weighted graph traversal and context assembly.

Retrieves relevant nodes from the SAGE graph by:
  1. Query decomposition — extract noun phrases, find anchor nodes
  2. Multi-anchor BFS — expand from all anchors simultaneously
  3. Structurally-aware ranking — hub dampening, bridge boosting
  4. Context assembly — format as markdown for LLM prompt injection

Inspired by SAGE (Self-Evolving Graph Memory): query decomposition and
structural gating concepts adapted to a heuristic-weighted SQLite graph.
"""

from __future__ import annotations

import re
from typing import Any

from config import DEFAULT_HOPS, DEFAULT_LIMIT
from graph_store import GraphStore


# Common stopwords to filter out of query tokens
_STOPWORDS = frozenset(
    "the a an is are was were be been have has had do does did will would could should may might must "
    "this that these those i me my we us our you your he him his she her it its they them their "
    "and or but nor so yet for of with at by from as into through during before after above below "
    "to in on off out over under again further then once here there when where why how all any both "
    "each few more most other some such no not only own same than too very can just now what which "
    "who about up down if because until while about into through during before after above below "
    .split()
)


class Reader:
    """Query the SAGE graph and assemble context for LLM prompts."""

    def __init__(self, graph_store: GraphStore | None = None):
        self.store = graph_store or GraphStore()

    # ── Query decomposition ─────────────────────────────────────────
    @staticmethod
    def _tokenize(query: str) -> list[str]:
        """Extract meaningful tokens from a query."""
        # Keep alphanumeric + internal dots (e.g., "SQLite.WAL"), drop punctuation
        tokens = re.findall(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?", query)
        return [t for t in tokens if t.lower() not in _STOPWORDS and len(t) > 1]

    def _find_anchors(self, query: str) -> list[dict[str, Any]]:
        """Find seed nodes in the graph matching query tokens.

        Returns a deduplicated list of anchor nodes scored by match quality.
        """
        tokens = self._tokenize(query)
        if not tokens:
            # Fallback: try the whole query as a single token
            tokens = [query.strip()]

        anchors: dict[int, dict[str, Any]] = {}
        for token in tokens:
            # Exact-ish search: substring match on label
            matches = self.store.search_nodes(token, limit=20)
            for m in matches:
                nid = m["id"]
                if nid not in anchors:
                    m["_match_tokens"] = set()
                    m["_exact_hits"] = 0
                    anchors[nid] = m
                anchors[nid]["_match_tokens"].add(token.lower())
                # Count exact word-boundary hits for scoring
                label_lower = m["label"].lower()
                if token.lower() in label_lower.split() or label_lower.startswith(token.lower()):
                    anchors[nid]["_exact_hits"] += 1

        # Score: exact hits * 2 + token overlap
        for a in anchors.values():
            a["_anchor_score"] = a["_exact_hits"] * 2 + len(a["_match_tokens"])

        # Sort by anchor score descending
        result = sorted(anchors.values(), key=lambda x: x["_anchor_score"], reverse=True)
        return result[:10]  # cap at 10 anchors

    # ── Retrieval ───────────────────────────────────────────────────
    def retrieve(
        self,
        query: str,
        max_nodes: int = DEFAULT_LIMIT,
        max_hops: int = DEFAULT_HOPS,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant nodes for *query*.

        Algorithm:
          1. Decompose query → find anchor nodes
          2. BFS from each anchor (bidirectional) up to max_hops
          3. Score each reached node: weight * confidence / (depth + 1) * anchor_score
          4. Apply hub dampening: divide by sqrt(degree) for high-degree nodes
          5. Return top max_nodes, deduplicated by node id
        """
        anchors = self._find_anchors(query)
        if not anchors:
            return []

        # Multi-anchor BFS
        all_results: dict[int, dict[str, Any]] = {}
        anchor_ids = {a["id"] for a in anchors}

        for anchor in anchors:
            anchor_id = anchor["id"]
            anchor_score = anchor.get("_anchor_score", 1)
            reached = self.store.bidirectional_neighbors(anchor_id, hops=max_hops, limit=100)
            for node in reached:
                nid = node["id"]
                # Initialize if first time seeing this node
                if nid not in all_results:
                    all_results[nid] = dict(node)
                    all_results[nid]["_anchor_scores"] = []
                    all_results[nid]["_paths"] = []
                # Aggregate anchor scores and paths
                all_results[nid]["_anchor_scores"].append(anchor_score)
                all_results[nid]["_paths"].append(
                    f"{anchor['label']} --[{node['via_relation']}]--> {node['label']}"
                )

        if not all_results:
            return []

        # Compute hub dampening: get degrees for all reached nodes
        degrees = self._compute_degrees(list(all_results.keys()))

        # Score and rank
        scored: list[tuple[float, dict[str, Any]]] = []
        for nid, node in all_results.items():
            # Base score from edge quality
            weight = node.get("via_weight", 1.0)
            confidence = node.get("via_confidence", 0.8)
            depth = node.get("depth", 1)

            # Multi-anchor bonus: sum of anchor scores (more anchors = more relevant)
            anchor_bonus = sum(node["_anchor_scores"])

            # Hub dampening: high-degree nodes get penalized
            degree = degrees.get(nid, 1)
            dampening = 1.0 / max(1.0, degree ** 0.3)  # mild dampening

            # Bridge boosting: if node connects to multiple anchors, boost
            bridge_bonus = 1.0 + 0.2 * (len(node["_anchor_scores"]) - 1)

            score = (
                weight
                * confidence
                / (depth + 1)
                * anchor_bonus
                * dampening
                * bridge_bonus
            )

            node["_retrieval_score"] = round(score, 4)
            node["_degree"] = degree
            node["_dampening"] = round(dampening, 4)
            scored.append((score, node))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Deduplicate (already keyed by id) and cap
        top = [node for _, node in scored[:max_nodes]]
        return top

    def _compute_degrees(self, node_ids: list[int]) -> dict[int, int]:
        """Return degree (total edge count) for each node."""
        degrees: dict[int, int] = {nid: 0 for nid in node_ids}
        import sqlite3
        with self.store._connect() as conn:
            placeholders = ",".join("?" * len(node_ids))
            # Outgoing
            cur = conn.execute(
                f"SELECT source_id, COUNT(*) FROM edges WHERE source_id IN ({placeholders}) GROUP BY source_id",
                node_ids,
            )
            for row in cur.fetchall():
                degrees[row[0]] = degrees.get(row[0], 0) + row[1]
            # Incoming
            cur = conn.execute(
                f"SELECT target_id, COUNT(*) FROM edges WHERE target_id IN ({placeholders}) GROUP BY target_id",
                node_ids,
            )
            for row in cur.fetchall():
                degrees[row[0]] = degrees.get(row[0], 0) + row[1]
        return degrees

    # ── Context assembly ────────────────────────────────────────────
    def to_context(
        self,
        query: str,
        max_nodes: int = DEFAULT_LIMIT,
        max_hops: int = DEFAULT_HOPS,
    ) -> str:
        """Retrieve relevant nodes and format as a markdown context block.

        Returns empty string if no results (caller should fall back to MEMORY.md).
        """
        nodes = self.retrieve(query, max_nodes=max_nodes, max_hops=max_hops)
        if not nodes:
            return ""

        lines = ["## Relevant Context (from SAGE memory graph)", ""]
        for node in nodes:
            label = node["label"]
            kind = node["kind"]
            relation = node.get("via_relation", "related_to")
            weight = node.get("via_weight", 1.0)
            confidence = node.get("via_confidence", 0.8)
            evidence = node.get("via_evidence", "")
            score = node.get("_retrieval_score", 0.0)
            degree = node.get("_degree", 0)

            lines.append(f"- **{label}** (`{kind}`) — score={score}, deg={degree}")
            lines.append(f"  - Relation: `{relation}` (weight={weight:.2f}, confidence={confidence:.2f})")
            if evidence:
                lines.append(f"  - Evidence: \"{evidence}\"")
            if node.get("_paths"):
                lines.append(f"  - Path: {'; '.join(node['_paths'][:2])}")
            lines.append("")

        return "\n".join(lines)

    # ── Quick query ─────────────────────────────────────────────────
    def quick_lookup(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Direct node search without traversal — fast fallback."""
        tokens = self._tokenize(query)
        results: dict[int, dict[str, Any]] = {}
        for token in tokens:
            for node in self.store.search_nodes(token, limit=limit):
                results[node["id"]] = node
        return sorted(results.values(), key=lambda x: x.get("updated_at", 0), reverse=True)[:limit]
