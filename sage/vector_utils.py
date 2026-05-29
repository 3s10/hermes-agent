#!/usr/bin/env python3
"""Vector utilities for SAGE RecMemory semantic store.

Lightweight embedding generation using sentence-transformers.
Falls back gracefully if model is not available.
"""

from __future__ import annotations

import array
import os
from typing import Sequence

MODEL_NAME = os.getenv("SAGE_EMBED_MODEL", "all-MiniLM-L6-v2")

# Lazy-loaded embedder — imported on first use so imports remain fast
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(MODEL_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{MODEL_NAME}': {exc}"
            ) from exc
    return _embedder


def embed(texts: str | Sequence[str]) -> list:
    """Return dense vector embeddings for *texts*.

    If a single string is passed, wraps it in a list.
    Each returned vector is a Python list of floats (384-d for MiniLM).
    """
    model = _get_embedder()
    if isinstance(texts, str):
        texts = [texts]
    vectors = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    return vectors.tolist()


def embed_single(text: str) -> list[float]:
    """Convenience: embed a single string."""
    return embed(text)[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    import math
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def vector_to_bytes(vec: list[float]) -> bytes:
    """Pack a float list into compact bytes for SQLite BLOB."""
    return array.array("f", vec).tobytes()


def bytes_to_vector(blob: bytes) -> list[float]:
    """Unpack a SQLite BLOB into a float list."""
    arr = array.array("f")
    arr.frombytes(blob)
    return arr.tolist()
