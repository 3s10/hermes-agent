# SAGE v2.0 — RecMemory Three-Store Architecture

Self-evolving graph memory with episodic + semantic layers based on CUHK/Wuhan University's RecMemory paper (May 2026).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CONTEXT ASSEMBLY                          │
│   (budgeted ~1200 chars injected into Hermes system prompt)     │
├──────────────┬────────────────────────┬──────────────────────┤
│  Conscious   │      Episodic          │      Semantic        │
│ (Phase 1)    │      (new)             │      (new)           │
│   40%        │       45%              │       15%            │
├──────────────┼────────────────────────┼──────────────────────┤
│ Existing     │  Narrative summaries   │  Atomic fact triples │
│ nodes+edges  │  of dense sessions     │  + dense vectors     │
│ weighted BFS │  (cluster-triggered)   │  + cosine search     │
│ graph        │                        │                      │
└──────────────┴────────────────────────┴──────────────────────┘
```

### Stores

| Store | File | Purpose | Trigger |
|-------|------|---------|---------|
| **Conscious** (Phase 1) | `memory_graph.db` | Entity-relation graph for fast retrieval | Every turn (writer extracts triples via LLM) |
| **Episodic** | `episodic_graph.db` | Narrative summaries of dense sessions | Density scan: when THETA_COUNT buffered turns in a cluster with avg sim > THETA_SIM |
| **Semantic** | `semantic_graph.db` | Atomic facts + dense vector embeddings | Extracted by LLM during compaction; buffer holds raw turns before processing |

---

## Files

| File | Role |
|------|------|
| `episodic_schema.sql` | SQLite schema for episodic store |
| `semantic_schema.sql` | SQLite schema for semantic store |
| `episodic_store.py` | CRUD for episodic clusters + episodes |
| `semantic_store.py` | CRUD for semantic facts + vectors + buffer |
| `vector_utils.py` | Embedding generation (`all-MiniLM-L6-v2`) + cosine similarity |
| `recmemory.py` | Orchestrator: buffer → density scan → LLM compaction → facts |
| `hermes_adapter.py` | Updated adapter: three-store budgeted context assembly |
| `test_recmemory.py` | End-to-end test suite (23 tests) |

---

## Configuration (Environment Variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `SAGE_PROFILE` | `default` | Which SAGE profile (affects DB paths) |
| `SAGE_THETA_SIM` | `0.70` | Cosine similarity threshold for clustering |
| `SAGE_THETA_COUNT` | `5` | Minimum items in a cluster to trigger compaction |
| `SAGE_CONTEXT_BUDGET` | `1200` | Max chars injected into Hermes system prompt |
| `SAGE_EPISODIC_RATIO` | `0.45` | Episodic portion of context budget |
| `SAGE_SEMANTIC_RATIO` | `0.15` | Semantic portion of context budget |
| `SAGE_CONSCIOUS_RATIO` | `0.40` | Conscious graph portion of context budget |
| `SAGE_EMBED_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model |
| `SAGE_COMPACT_MODEL` | `kimi-k2.6` | LLM for narrative compaction (via Ollama) |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |

---

## How It Works

### Ingestion Flow (per conversation turn)

1. **Hermes adapter** calls `ingest_turn(user_msg, assistant_msg)`
2. **Phase 1 writer** extracts entity-relation triples via LLM → `memory_graph.db`
3. **RecMemory** buffers raw turn text → `subconscious_buffer` in `semantic_graph.db`
4. Done — no compaction yet (lazy, on demand)

### Compaction Flow (triggered by cron or idle time)

1. **`scan_and_compact()`** pulls pending buffer entries
2. Computes embeddings (if missing)
3. Greedy density clustering: union-find by cosine similarity >= THETA_SIM
4. For clusters reaching THETA_COUNT → **LLM compaction**:
   - Model: kimi-k2.6 via Ollama
   - Input: raw turns
   - Output: narrative summary + atomic facts
5. Stores episode in `episodic_graph.db`
6. Stores extracted facts in `semantic_graph.db` with embeddings
7. Bridges episode ↔ facts
8. Marks buffer items `processed`

### Retrieval Flow (per query)

1. **Conscious layer**: existing SAGE graph BFS traversal
2. **Episodic layer**: keyword search on topic/summary, ranked by access_count + triggered_at
3. **Semantic layer**: vector search by query embedding cosine similarity
4. **Budget assembly**: concatenate sections with 40/45/15 allocation
5. Injected into Hermes system prompt as `[Episodic Memory]`, `[Semantic Memory]`, `[Conscious Memory]`

---

## Usage

### Manual Compaction

```bash
cd ~/.hermes/sage && source .venv/bin/activate
python3 -c "
from hermes_adapter import SageMemoryProvider
p = SageMemoryProvider()
p.trigger_compaction()
"
```

### Query Context

```python
from hermes_adapter import SageMemoryProvider
p = SageMemoryProvider()
ctx = p.get_memory_context("how do I fix SQLite WAL mode?")
print(ctx)
```

### Test Suite

```bash
cd ~/.hermes/sage && source .venv/bin/activate && python3 test_recmemory.py
```

---

## Cron Jobs

### Nightly Compaction (recommended)

Run density scan + compaction every night at 2 AM for all active profiles.

### Profile Isolation

Episodic and semantic stores follow the same profile pattern as Phase 1:
- `SAGE_PROFILE=default` → `~/.hermes/sage/episodic_graph.db`
- `SAGE_PROFILE=work`     → `~/.hermes/sage/profiles/work/episodic_graph.db`

This preserves your existing `default` vs `work` graph separation.

---

## Backups

Per user rule: **always backup before DB writes**.

Backups are created automatically by the optimizer and manual compaction scripts with timestamps:
```
memory_graph.db.bak.20260520_143025
episodic_graph.db.bak.20260520_143025
semantic_graph.db.bak.20260520_143025
```

---

## LLM Routing

Per user policy (May 2026):
- **kimi-k2.6 (Ollama)**: Default for all tasks including compaction + extraction
- **qwen3.5-9b-uncensored (LM Studio)**: ONLY for cron optimizer, never primary
- **Local 890M**: Only for ICC pipeline, SAGE cron, explicitly requested tasks

The `SAGE_COMPACT_MODEL` uses kimi-k2.6 via Ollama. If Ollama is unavailable, compaction falls back to heuristic extraction (topic from keywords, summary from first 300 chars).

---

## Performance Notes

- **Embedding model**: `all-MiniLM-L6-v2` (384-d, ~22MB, runs locally, no GPU needed)
- **Vector search**: Brute-force cosine over all embeddings (fast for <10K facts)
- **Clustering**: Union-find O(N α(N)) on pending buffer (fast for <500 items)
- **SQLite WAL mode**: All three DBs use WAL for concurrent reads + safe compaction
- **Token savings**: ~87% reduction vs eager LLM compaction (per paper) because compaction triggers only when density threshold is reached

---

## Future Work

- [ ] ANN index for >10K semantic facts (FAISS / hnswlib)
- [ ] Episodic store decay: archive low-access narratives after 90 days
- [ ] Cross-episode deduplication: merge clusters with overlapping topics
- [ ] GPU-accelerated batch embedding for large buffer dumps
- [ ] Profile work: create `profiles/work/` episodic + semantic databases
- [ ] Board-reviewed plan: run The Board on major schema changes (as done here)
- [ ] The Board caught ICC hallucination in v3.2 deployment — review log in `~/.hermes/skills/autonomous-ai-agents/triad-review/references/`

---

## References

- RecMemory paper: (Chinese University of Hong Kong / Wuhan University, May 2026)
- Discussion video: https://youtu.be/lPKOJxfsGG4
- SAGE Phase 1: `graph_store.py`, `reader.py`, `writer.py`, `feedback.py`, `feedback_loop.py`, `optimizer.py`
- Triad Review skill: `~/.hermes/skills/autonomous-ai-agents/triad-review/SKILL.md`

---

Built 2026-05-20 by Hermes Agent (kimi-k2.6) with Board Review planning.
