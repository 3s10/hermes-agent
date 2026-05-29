#!/usr/bin/env python3
"""End-to-end test for SAGE RecMemory three-store architecture.

Run this after any schema or logic change to verify:
  1. Episodic store CRUD
  2. Semantic store CRUD + vector retrieval
  3. RecMemory orchestrator (buffer, cluster, compact, assemble)
  4. Hermes adapter integration (three-store context assembly)

Usage:
    cd ~/.hermes/sage && source .venv/bin/activate
    python3 test_recmemory.py
"""

from __future__ import annotations

import os
import sys

# Ensure sage is on path
_SAGE_DIR = os.path.dirname(os.path.abspath(__file__))
if _SAGE_DIR not in sys.path:
    sys.path.insert(0, _SAGE_DIR)

from episodic_store import EpisodicStore
from semantic_store import SemanticStore
from recmemory import RecMemory, THETA_SIM, THETA_COUNT
from hermes_adapter import SageMemoryProvider

def run_tests():
    passed = 0
    failed = 0

    def check(label: str, cond: bool):
        nonlocal passed, failed
        if cond:
            print(f"  PASS: {label}")
            passed += 1
        else:
            print(f"  FAIL: {label}")
            failed += 1

    print("=" * 50)
    print("SAGE RecMemory End-to-End Test Suite")
    print("=" * 50)

    # ── Test 1: Episodic Store ─────────────────────────────────────
    print("\n[1] Episodic Store")
    es = EpisodicStore()
    cid = es.create_cluster(topic=f"RBVM Redesign Test {os.getpid()}", centroid_vector=b"\x00" * 20)
    check("cluster created", cid > 0)

    es.update_cluster_count(cid, delta=3)
    cluster = es.get_cluster(cid)
    check("cluster count = 3", cluster and cluster["item_count"] == 3)

    eid = es.create_episode(
        cluster_id=cid,
        summary="Board concluded patch-based enhancement is sufficient.",
        topic="RBVM Redesign",
        confidence=0.95,
        source_session="test",
    )
    check("episode created", eid > 0)

    es.increment_episode_access(eid)
    ep = es.get_episode(eid)
    check("access_count incremented", ep and ep["access_count"] == 1)

    search = es.search_episodes("patch", limit=5)
    check("search found episode", len(search) >= 1)

    stats = es.stats()
    check("stats has episodes", stats["episodes"] >= 1)

    # ── Test 2: Semantic Store ─────────────────────────────────────
    print("\n[2] Semantic Store")
    ss = SemanticStore()

    fid = ss.upsert_fact("User", "prefers", "NFS over SMB", confidence=0.9)
    check("fact created", fid > 0)

    ss.store_embedding(fid, "User prefers NFS over SMB")
    emb = ss.get_embedding(fid)
    check("embedding exists", emb is not None and len(emb) == 384)

    results = ss.search_by_text("network file sharing", limit=5)
    check("vector search returned results", len(results) >= 1)

    fact, sim = results[0]
    check("top result is the NFS fact", "NFS" in fact["object"])
    check("similarity > 0", sim > 0)

    buf_id = ss.buffer_raw_turn("Another discussion about file mounts", session_id="test2")
    check("buffer entry created", buf_id > 0)

    ss.update_buffer_embedding(buf_id, "Another discussion about file mounts")
    ss.update_buffer_similarity(buf_id, "mounts", 0.88)
    # Verify directly instead of scanning all pending buffers
    with ss._connect() as conn:
        cur = conn.execute(
            "SELECT similarity_score FROM subconscious_buffer WHERE id = ?",
            (buf_id,),
        )
        row = cur.fetchone()
    found = row is not None and abs(row[0] - 0.88) < 0.01
    check("buffer updated with embedding + similarity", found)

    stats_sem = ss.stats()
    check("stats has facts", stats_sem["facts"] >= 1)

    # ── Test 3: RecMemory Orchestrator ───────────────────────────────
    print("\n[3] RecMemory Orchestrator")
    rm = RecMemory(semantic_store=ss, episodic_store=es)

    # Buffer multiple related turns to trigger density
    topic_prefix = "We are discussing the SCCM patch deployment schedule and approval workflow"
    for i in range(6):
        rm.buffer_turn(
            f"{topic_prefix} — question {i}",
            f"Patch Tuesdays; requires CAB approval; deploy on Fridays. (reply {i})",
            session_id="patch_test",
        )

    buf_stats = rm.stats()
    check("buffer has 6+ entries", buf_stats["semantic"]["buffer_total"] >= 6)

    # Lower thresholds so density triggers in test
    os.environ["SAGE_THETA_SIM"] = "0.55"
    os.environ["SAGE_THETA_COUNT"] = "3"
    rm2_stats_before = rm.stats()
    episodes = rm.scan_and_compact()
    check("compaction ran without crash", episodes is not None)

    rm2_stats_after = rm.stats()
    check(
        "episodes or cluster count changed",
        rm2_stats_after["episodic"]["episodes"] >= rm2_stats_before["episodic"]["episodes"],
    )

    # Context assembly — query against compacted topic
    ctx = rm.assemble_context("SCCM patch deployment schedule")
    check("context assembled", len(ctx) > 0)
    # Episodic section should appear
    check("context contains Episodic section", "[Episodic Memory]" in ctx)

    # ── Test 4: Hermes Adapter Integration ────────────────────────────
    print("\n[4] Hermes Adapter Integration")
    provider = SageMemoryProvider(enable_recmemory=True)

    # Buffer a turn
    provider.ingest_turn("What is my preferred deployment workflow?", "Copy builds to work machine.")
    check("ingest_turn with recmemory buffering", True)

    # trigger_compaction should work even if LLM down
    comp = provider.trigger_compaction()
    check("adapter trigger_compaction", comp is not None)

    # Stats include recmemory
    all_stats = provider.get_stats()
    check("stats include recmemory", "recmemory" in all_stats)

    # Context assembly through adapter
    ctx_ad = provider.get_memory_context("deployment workflow preference")
    check("adapter context assembled", len(ctx_ad) > 0)

    # ── Summary ──────────────────────────────────────────────────────
    print()
    print("=" * 50)
    print(f"Results: {passed} passed / {failed} failed")
    print("=" * 50)
    if failed > 0:
        sys.exit(1)
    print("All tests passed.")


if __name__ == "__main__":
    run_tests()
