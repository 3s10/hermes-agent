#!/usr/bin/env python3
"""RecMemory orchestrator — bridges subconscious buffer → semantic facts → episodic narratives.

Architecture (from CUHK/Wuhan University paper, May 2026):
  ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
  │  Subconscious   │────▶│    Semantic     │────▶│   Episodic      │
  │  Buffer (raw)   │     │   Store (facts) │     │  Store (narratives)
  └─────────────────┘     └─────────────────┘     └─────────────────┘
         │                         │                         │
         │                         │                         │
         ▼                         ▼                         ▼
   subconscious_buffer         facts/vectors            episodes
   (text embeddings)        (isolated / absorbed)     (compacted stories)

Trigger mechanism:
  - Raw turns accumulate in subconscious_buffer
  - Density scan: cluster turns by embedding cosine similarity
  - If a cluster reaches THETA_COUNT items with avg similarity > THETA_SIM
    → invoke LLM to compactify into episodic narrative
    → extract atomic facts into semantic store
    → mark buffer items processed

Context assembly at query time:
  - 40% existing SAGE graph (conscious working memory)
  - 45% episodic narratives (relevant clusters)
  - 15% semantic atomic facts (vector similarity)
"""

from __future__ import annotations

import os
import re
import json
import math
import urllib.request
from typing import Any
from collections import defaultdict

from vector_utils import embed_single, vector_to_bytes, bytes_to_vector, cosine_similarity
from semantic_store import SemanticStore
from episodic_store import EpisodicStore

# Prefer config.py credentials (has hardcoded Ollama Cloud fallbacks)
_OLLAMA_URL = ""
_OLLAMA_KEY = ""
_OLLAMA_MODEL = ""
try:
    from config import OLLAMA_URL, OLLAMA_KEY, OLLAMA_MODEL
    _OLLAMA_URL = OLLAMA_URL
    _OLLAMA_KEY = OLLAMA_KEY
    _OLLAMA_MODEL = OLLAMA_MODEL
except Exception:
    # config.py unavailable — fall back to env vars
    _OLLAMA_URL = os.getenv("SAGE_OLLAMA_URL", "")
    _OLLAMA_KEY = os.getenv("SAGE_OLLAMA_KEY", "")
    _OLLAMA_MODEL = os.getenv("SAGE_OLLAMA_MODEL", "kimi-k2.6")

# ── Configuration ─────────────────────────────────────────────────
# Defaults from RecMemory paper (May 2026) — calibrated for SAGE
THETA_SIM = float(os.getenv("SAGE_THETA_SIM", "0.70"))
THETA_COUNT = int(os.getenv("SAGE_THETA_COUNT", "5"))
CONTEXT_BUDGET_CHARS = int(os.getenv("SAGE_CONTEXT_BUDGET", "1200"))
EPISODIC_RATIO = float(os.getenv("SAGE_EPISODIC_RATIO", "0.45"))
SEMANTIC_RATIO = float(os.getenv("SAGE_SEMANTIC_RATIO", "0.15"))
CONSCIOUS_RATIO = float(os.getenv("SAGE_CONSCIOUS_RATIO", "0.40"))


def _llm_compact(texts: list[str]) -> dict[str, Any]:
    """Call LLM to compact raw turns into an episodic narrative + facts.

    Returns: {"summary": str, "topic": str, "facts": [{"subject","predicate","object","confidence"}]}
    Uses kimi-k2.6 via Ollama by default (user's explicit policy).
    """
    prompt_text = (
        "You are a memory consolidation engine. Your job is to read raw conversation turns "
        "and produce a compact episodic narrative plus extracted atomic facts.\n\n"
        "RULES:\n"
        "1. Summary: 3-5 sentences describing what happened, decisions made, and context.\n"
        "2. Topic: A 2-4 word label for the dominant topic.\n"
        "3. Facts: Extract 2-5 key atomic facts as JSON triples.\n"
        "   Format: [{\"subject\":\"...\",\"predicate\":\"...\",\"object\":\"...\",\"confidence\":0.0-1.0}]\n"
        "4. Do NOT include timestamps as primary content.\n"
        "5. Focus on *decisions*, *preferences*, and *constraints* — actionable memory.\n\n"
        "RAW TURNS:\n"
        + "\n---\n".join(texts)
        + "\n\n"
        "OUTPUT FORMAT (JSON only):\n"
        '{"summary":"...","topic":"...","facts":[{"subject":"...","predicate":"...","object":"...","confidence":0.0}]}'
    )

    # Prefer Ollama Cloud (kimi-k2.6) if credentials populated; fall back to local
    use_cloud = bool(_OLLAMA_URL and _OLLAMA_KEY)
    host = _OLLAMA_URL if use_cloud else os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = _OLLAMA_MODEL if use_cloud else os.getenv("SAGE_COMPACT_MODEL", "qwen3:latest")

    if use_cloud:
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a memory consolidation engine."},
                {"role": "user", "content": prompt_text},
            ],
            "temperature": 0.3,
            "max_tokens": 2048,
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_OLLAMA_KEY}",
        }
        endpoint = f"{host}/v1/chat/completions"
    else:
        payload = json.dumps({
            "model": model,
            "prompt": prompt_text,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 2048},
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        endpoint = f"{host}/api/generate"

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if use_cloud:
                raw = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            else:
                raw = data.get("response", "")
    except urllib.error.HTTPError as exc:
        if use_cloud and exc.code in (401, 404):
            print(f"[RecMemory] Cloud LLM failed ({exc.code}), retrying with local qwen3...")
            fallback_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            fallback_model = os.getenv("SAGE_COMPACT_MODEL", "qwen3:latest")
            local_payload = json.dumps({
                "model": fallback_model,
                "prompt": prompt_text,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 2048},
            }).encode("utf-8")
            local_req = urllib.request.Request(
                f"{fallback_host}/api/generate",
                data=local_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(local_req, timeout=120) as local_resp:
                    data = json.loads(local_resp.read().decode("utf-8"))
                    raw = data.get("response", "")
            except Exception as exc2:
                print(f"[RecMemory] Local fallback also failed: {exc2}")
                return _llm_fallback(texts)
        else:
            print(f"[RecMemory] LLM compaction failed: {exc}")
            return _llm_fallback(texts)
    except Exception as exc:
        print(f"[RecMemory] LLM compaction failed: {exc}")
        return _llm_fallback(texts)

    m = re.search(r'\{.*\}', raw, re.DOTALL)
    if m:
        parsed = json.loads(m.group())
    else:
        parsed = json.loads(raw)
    return parsed


def _llm_fallback(texts: list[str]) -> dict[str, Any]:
    """Fallback when no LLM is available: truncated summary, zero facts."""
    all_text = " ".join(texts)
    topic = " ".join(texts[0].split()[:3]).strip() or "session memory"
    summary = all_text[:300] + ("..." if len(all_text) > 300 else "")
    return {"summary": summary, "topic": topic, "facts": []}

def _llm_fallback(texts: list[str]) -> dict[str, Any]:
    """Fallback when no LLM is available: truncated summary, zero facts."""
    all_text = " ".join(texts)
    topic = " ".join(texts[0].split()[:3]).strip() or "session memory"
    summary = all_text[:300] + ("..." if len(all_text) > 300 else "")
    return {"summary": summary, "topic": topic, "facts": []}


class RecMemory:
    """High-level orchestrator for subconscious → semantic → episodic pipeline."""

    def __init__(
        self,
        semantic_store: SemanticStore | None = None,
        episodic_store: EpisodicStore | None = None,
    ):
        self.semantic = semantic_store or SemanticStore()
        self.episodic = episodic_store or EpisodicStore()

    # ── Subconscious Buffer Ingestion ──────────────────────────────
    def buffer_turn(self, user_message: str, assistant_message: str, session_id: str | None = None) -> int:
        """Store a raw conversation turn in the subconscious buffer.
        Returns the buffer entry ID."""
        text = f"User: {user_message}\nAssistant: {assistant_message}"
        return self.semantic.buffer_raw_turn(text, session_id=session_id)

    # ── Density Detection & Compaction ─────────────────────────────
    def scan_and_compact(
        self,
        theta_sim: float = THETA_SIM,
        theta_count: int = THETA_COUNT,
    ) -> list[dict[str, Any]]:
        """Scan pending buffer entries, cluster by similarity, compact dense clusters.

        Returns list of newly created episode records.
        """
        pending = self.semantic.get_pending_buffer(limit=500)
        if len(pending) < theta_count:
            return []

        # Compute embeddings for all pending entries that lack them
        for row in pending:
            if row.get("embedding") is None:
                text = row["raw_text"]
                try:
                    self.semantic.update_buffer_embedding(row["id"], text)
                except Exception as exc:
                    print(f"[RecMemory] Embedding failed for buffer {row['id']}: {exc}")
                    continue

        # Re-fetch with embeddings
        pending = self.semantic.get_pending_buffer(limit=500)
        pending = [r for r in pending if r.get("embedding") is not None]
        if len(pending) < theta_count:
            return []

        # Cluster by greedy density scan (greedy agglomerative)
        clusters = self._cluster_buffer(pending, theta_sim, theta_count)
        episodes: list[dict[str, Any]] = []

        for cluster_items in clusters:
            if len(cluster_items) < theta_count:
                continue

            texts = [item["raw_text"] for item in cluster_items]

            # LLM compactification
            compact = _llm_compact(texts)
            summary = compact.get("summary", "")
            topic = compact.get("topic", "unknown")
            facts = compact.get("facts", [])

            # Compute avg similarity & derive theta values used
            vectors = [bytes_to_vector(item["embedding"]) for item in cluster_items]
            avg_sim = self._avg_pairwise_sim(vectors)

            # Create episode
            cluster = self.episodic.find_cluster_by_topic(topic)
            if cluster:
                cid = cluster["id"]
                self.episodic.update_cluster_count(cid, delta=len(cluster_items))
            else:
                centroid = self._centroid(vectors)
                cid = self.episodic.create_cluster(
                    topic=topic, centroid_vector=vector_to_bytes(centroid)
                )
                self.episodic.update_cluster_count(cid, delta=len(cluster_items))

            session_ids = sorted(set(
                item.get("session_id") or "unknown" for item in cluster_items
            ))
            eid = self.episodic.create_episode(
                cluster_id=cid,
                summary=summary,
                topic=topic,
                confidence=0.85,
                theta_sim=avg_sim,
                theta_count=len(cluster_items),
                source_session=session_ids[0] if session_ids else None,
            )

            # Extracted facts → semantic store
            for f in facts:
                try:
                    fid = self.semantic.upsert_fact(
                        subject=f.get("subject", ""),
                        predicate=f.get("predicate", ""),
                        object_=f.get("object", ""),
                        confidence=f.get("confidence", 0.8),
                        source="recmemory_compaction",
                    )
                    self.semantic.store_embedding(
                        fid,
                        f"{f.get('subject','')} {f.get('predicate','')} {f.get('object','')}",
                    )
                    self.semantic.bridge_fact_to_episode(fid, eid)
                    self.episodic.link_fact(eid, fid)
                except Exception as exc:
                    print(f"[RecMemory] Fact extraction failed: {exc}")

            # Mark buffer items processed
            for item in cluster_items:
                self.semantic.mark_buffer_processed(item["id"])

            episodes.append(self.episodic.get_episode(eid))

        return episodes

    # ── Private: clustering ───────────────────────────────────────────
    @staticmethod
    def _cluster_buffer(pending: list[dict[str, Any]], theta_sim: float, theta_count: int) -> list[list[dict[str, Any]]]:
        """Greedy density-based clustering.

        Algorithm:
          1. Build similarity graph (cosine sim > theta_sim)
          2. Find connected components
          3. For components > theta_count, keep as one cluster
          4. For smaller components, leave as pending
        """
        n = len(pending)
        vectors = [bytes_to_vector(r["embedding"]) for r in pending]

        # Union-find
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i + 1, n):
                sim = cosine_similarity(vectors[i], vectors[j])
                if sim >= theta_sim:
                    union(i, j)

        groups: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            groups[find(idx)].append(idx)

        clusters: list[list[dict[str, Any]]] = []
        for members in groups.values():
            if len(members) >= theta_count:
                clusters.append([pending[i] for i in members])

        return clusters

    @staticmethod
    def _avg_pairwise_sim(vectors: list[list[float]]) -> float:
        if len(vectors) < 2:
            return 1.0
        total = 0.0
        count = 0
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                total += cosine_similarity(vectors[i], vectors[j])
                count += 1
        return total / count if count else 1.0

    @staticmethod
    def _centroid(vectors: list[list[float]]) -> list[float]:
        dim = len(vectors[0])
        n = len(vectors)
        return [sum(v[i] for v in vectors) / n for i in range(dim)]

    # ── Context Assembly (for Hermes adapter) ─────────────────────────
    def assemble_context(
        self,
        query: str,
        budget_chars: int = CONTEXT_BUDGET_CHARS,
        graph_ctx: str = "",
    ) -> str:
        """Assemble memory context from all three stores for a given query.

        Budget allocation:
          conscious (existing graph) : budget * CONSCIOUS_RATIO
          episodic                    : budget * EPISODIC_RATIO
          semantic                    : budget * SEMANTIC_RATIO

        If graph_ctx is provided (from existing SAGE reader), that occupies the conscious
        portion. Otherwise we only allocate semantic+episodic.
        """
        total = budget_chars
        parts: list[str] = []

        # 1. Conscious (existing SAGE graph context) — passed in as graph_ctx
        conscious_budget = int(total * CONSCIOUS_RATIO)
        conscious = (graph_ctx or "")[:conscious_budget]
        if conscious:
            parts.append(f"[Conscious Memory]\n{conscious}")

        # 2. Episodic (narratives relevant to query)
        episodic_budget = int(total * EPISODIC_RATIO)
        episodic_ctx = self._retrieve_episodic(query, episodic_budget)
        if episodic_ctx:
            parts.append(f"[Episodic Memory]\n{episodic_ctx}")

        # 3. Semantic (atomic facts)
        semantic_budget = int(total * SEMANTIC_RATIO)
        semantic_ctx = self._retrieve_semantic(query, semantic_budget)
        if semantic_ctx:
            parts.append(f"[Semantic Memory]\n{semantic_ctx}")

        return "\n\n".join(parts)

    def _retrieve_episodic(self, query: str, budget: int) -> str:
        """Find episodes by topic matching or summary keyword search."""
        import re as _re
        tokens = _re.findall(r"[A-Za-z0-9]+", query)
        tokens = [t.lower() for t in tokens if len(t) > 2]
        if not tokens:
            return ""

        # Search by topic first, then summary
        episodes: dict[int, dict[str, Any]] = {}
        for token in tokens:
            for ep in self.episodic.search_episodes(token, limit=10):
                episodes[ep["id"]] = ep

        if not episodes:
            return ""

        # Rank by recency + access_count
        scored = sorted(
            episodes.values(),
            key=lambda e: (e.get("access_count", 0), e.get("triggered_at", 0)),
            reverse=True,
        )

        lines: list[str] = []
        used = 0
        for ep in scored:
            line = f"- {ep['topic']}: {ep['summary']}"
            if used + len(line) + 1 > budget:
                break
            lines.append(line)
            used += len(line) + 1
            self.episodic.increment_episode_access(ep["id"])

        return "\n".join(lines)

    def _retrieve_semantic(self, query: str, budget: int) -> str:
        """Find atomic facts by vector similarity."""
        try:
            results = self.semantic.search_by_text(query, limit=10)
        except Exception:
            return ""
        if not results:
            return ""

        lines: list[str] = []
        used = 0
        for fact, sim in results:
            if sim < 0.5:  # threshold out noise
                continue
            line = (
                f"- {fact['subject']} {fact['predicate']} {fact['object']} "
                f"(conf={fact['confidence']:.2f})"
            )
            if used + len(line) + 1 > budget:
                break
            lines.append(line)
            used += len(line) + 1
            self.semantic.increment_access(fact["id"])

        return "\n".join(lines)

    # ── Stats ────────────────────────────────────────────────────────
    def stats(self) -> dict[str, Any]:
        return {
            "episodic": self.episodic.stats(),
            "semantic": self.semantic.stats(),
            "theta_sim": THETA_SIM,
            "theta_count": THETA_COUNT,
        }
