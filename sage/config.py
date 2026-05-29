"""Central configuration for SAGE memory graph."""

import os
from pathlib import Path

# Base paths
_SAGE_PROFILE = os.getenv("SAGE_PROFILE", "default")
SAGE_ROOT = Path("/home/tristen/.hermes/sage")
PROFILE_ROOT = SAGE_ROOT / "profiles" / _SAGE_PROFILE if _SAGE_PROFILE != "default" else SAGE_ROOT

DB_PATH = Path(os.getenv("SAGE_DB", str(PROFILE_ROOT / "memory_graph.db")))
SCHEMA_PATH = Path(os.getenv("SAGE_SCHEMA", str(SAGE_ROOT / "schema.sql")))
STATS_PATH = Path(os.getenv("SAGE_STATS_PATH", str(PROFILE_ROOT / "stats.json")))

# LLM endpoints
# Reader (fast, local): LM Studio on :1234 with qwen3.5-9b-mtp
LLAMA_URL = os.getenv("SAGE_LLAMA_URL", "http://127.0.0.1:1234/v1/chat/completions")
LLAMA_MODEL = os.getenv("SAGE_LLAMA_MODEL", "qwen3.5-9b-mtp")

# Writer (heavy, cloud-like via local): llama-server on :8080 with Qwen3-14B-Q8_0.gguf
OLLAMA_URL = os.getenv("SAGE_OLLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
OLLAMA_MODEL = os.getenv("SAGE_OLLAMA_MODEL", "Qwen3-14B-Q8_0.gguf")
OLLAMA_KEY = os.getenv("SAGE_OLLAMA_KEY", "")  # No key needed for local llama-server

# Graph tuning
DEFAULT_EDGE_WEIGHT = float(os.getenv("SAGE_DEFAULT_WEIGHT", "1.0"))
WEIGHT_BOOST = float(os.getenv("SAGE_WEIGHT_BOOST", "0.15"))
MAX_WEIGHT = float(os.getenv("SAGE_MAX_WEIGHT", "10.0"))
PRUNE_DAYS = int(os.getenv("SAGE_PRUNE_DAYS", "180"))
MIN_WEIGHT_KEEP = float(os.getenv("SAGE_MIN_WEIGHT_KEEP", "2.0"))

# Retrieval
DEFAULT_HOPS = int(os.getenv("SAGE_DEFAULT_HOPS", "2"))
DEFAULT_LIMIT = int(os.getenv("SAGE_DEFAULT_LIMIT", "10"))