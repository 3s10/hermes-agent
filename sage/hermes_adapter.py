#!/usr/bin/env python3
"""Hermes adapter for SAGE memory graph.

Provides a clean bridge between Hermes Agent and the SAGE graph memory system.
Hermes can call this adapter instead of reading flat MEMORY.md/USER.md files.

Integration point (Hermes side):
  In agent/system_prompt.py ~line 236, replace:
      mem_block = agent._memory_store.format_for_system_prompt("memory")
  With:
      from sage.hermes_adapter import SageMemoryProvider
      provider = SageMemoryProvider()
      mem_block = provider.get_memory_context(query=latest_user_message)

The adapter is designed to be non-breaking:
  - If SAGE graph is empty, returns "" (Hermes falls back to MEMORY.md)
  - If SAGE reader fails, returns "" (Hermes falls back to MEMORY.md)
  - All errors are caught and logged, never crash the agent loop
"""

from __future__ import annotations

import os
from typing import Any

# Ensure sage modules are importable when running from Hermes context
_SAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAGE_DIR not in (None, "") and _SAGE_DIR not in os.sys.path:
    os.sys.path.insert(0, _SAGE_DIR)

from graph_store import GraphStore
from reader import Reader
from writer import Writer
from feedback import FeedbackLoop

# RecMemory three-store architecture (optional — non-breaking fallback)
_RecMemory = None
try:
    from recmemory import RecMemory, THETA_SIM, THETA_COUNT
    _RecMemory = RecMemory
except Exception as _exc:
    _RecMemory = None


class SageMemoryProvider:
    """Drop-in memory provider for Hermes Agent.

    Usage:
        provider = SageMemoryProvider()
        context = provider.get_memory_context("how do I fix SQLite WAL?")
        # context is markdown suitable for system prompt injection
    """

    def __init__(
        self,
        graph_store: GraphStore | None = None,
        max_nodes: int = 10,
        max_hops: int = 2,
        enable_recmemory: bool = True,
    ):
        self.store = graph_store or GraphStore()
        self.reader = Reader(self.store)
        self.writer = Writer(self.store)
        self.feedback = FeedbackLoop(self.store)
        self.max_nodes = max_nodes
        self.max_hops = max_hops

        # RecMemory three-store orchestrator (lazy init)
        self._recmemory = None
        self._enable_recmemory = enable_recmemory and _RecMemory is not None
        if self._enable_recmemory:
            try:
                self._recmemory = _RecMemory()
            except Exception as exc:
                print(f"[SAGE] RecMemory init failed (falling back to graph-only): {exc}")
                self._enable_recmemory = False

    # ── Retrieval for Hermes system prompt ──────────────────────────
    def get_memory_context(
        self,
        query: str,
        max_nodes: int | None = None,
        max_hops: int | None = None,
    ) -> str:
        """Retrieve relevant memory context for *query*.

        SAGE Phase 1 (existing graph): budget 40%
        Episodic (narratives): budget 45%
        Semantic (atomic facts): budget 15%

        Returns empty string if no relevant context found (caller should fall
        back to flat MEMORY.md).
        """
        try:
            # 1. Conscious layer — existing traversed graph context
            conscious_ctx = self.reader.to_context(
                query,
                max_nodes=max_nodes or self.max_nodes,
                max_hops=max_hops or self.max_hops,
            )

            # 2. If RecMemory is available, assemble episodic+semantic on top
            if self._enable_recmemory and self._recmemory:
                full_ctx = self._recmemory.assemble_context(
                    query=query,
                    budget_chars=1200,
                    graph_ctx=conscious_ctx,
                )
                return full_ctx

            # Fallback to Phase 1 graph only
            return conscious_ctx or ""
        except Exception as exc:
            print(f"[SAGE] get_memory_context failed: {exc}")
            return ""

    def trigger_compaction(self) -> list[dict[str, Any]]:
        """Run the theta-density trigger to compact buffer into episodes.

        Call after a session (or during idle time) to process buffered turns.
        """
        if not self._enable_recmemory or not self._recmemory:
            return []
        try:
            return self._recmemory.scan_and_compact()
        except Exception as exc:
            print(f"[SAGE] trigger_compaction failed: {exc}")
            return []

    # ── Ingestion from conversation turns ────────────────────────────
    def ingest_turn(
        self,
        user_message: str,
        assistant_message: str,
        source: str = "conversation",
    ) -> list[dict[str, Any]]:
        """Extract triples from a conversation turn and store in graph.

        Also buffers the raw turn into the RecMemory subconscious layer
        for later episodic compaction.

        Returns list of stored triple dicts. Non-fatal on failure.
        """
        text = f"User: {user_message}\nAssistant: {assistant_message}"
        # RecMemory: buffer raw turn
        if self._enable_recmemory and self._recmemory:
            try:
                self._recmemory.buffer_turn(user_message, assistant_message)
            except Exception as exc:
                print(f"[SAGE] recmemory_buffer failed: {exc}")

        # Phase 1 graph: extract structured triples
        try:
            return self.writer.ingest(text, source=source)
        except Exception as exc:
            print(f"[SAGE] ingest_turn failed: {exc}")
            return []

    # ── Feedback logging ────────────────────────────────────────────
    def log_miss(
        self,
        query: str,
        retrieved_context: str,
        expected_labels: list[str],
    ) -> list[int]:
        """Log a retrieval miss for later weight boosting.

        Called when Hermes fails to use relevant memory. Returns feedback ids.
        """
        try:
            return self.feedback.detect_miss_from_session(
                query=query,
                retrieved_nodes=[{"label": line.strip()} for line in retrieved_context.splitlines() if line.strip()],
                expected_labels=expected_labels,
            )
        except Exception as exc:
            print(f"[SAGE] log_miss failed: {exc}")
            return []

    def process_pending_feedback(self) -> dict[str, Any]:
        """Apply weight boosts from logged misses. Call periodically."""
        try:
            return self.feedback.process_pending()
        except Exception as exc:
            print(f"[SAGE] process_pending_feedback failed: {exc}")
            return {"processed": 0, "skipped": 0, "total_pending": 0, "boosted_edges": []}

    # ── Stats / diagnostics ─────────────────────────────────────────
    def get_stats(self) -> dict[str, Any]:
        """Quick diagnostics for the memory graph + RecMemory."""
        try:
            out = {
                "graph": self.store.stats(),
                "feedback": self.feedback.get_stats(),
            }
            if self._enable_recmemory and self._recmemory:
                out["recmemory"] = self._recmemory.stats()
            return out
        except Exception as exc:
            print(f"[SAGE] get_stats failed: {exc}")
            return {"graph": {}, "feedback": {}}

    # ── Migration helpers ───────────────────────────────────────────
    def export_graph(self) -> dict[str, Any]:
        """Serialize graph for migration to GPU server."""
        return self.store.export_graph()
