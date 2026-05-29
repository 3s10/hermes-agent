#!/usr/bin/env python3
"""LLM-based memory writer: extracts entity-relation triples from text.

Calls the Ollama cloud API (kimi-k2.6) to turn conversation excerpts into
structured triples, then persists them into the graph store.

Usage:
    from writer import Writer
    w = Writer(GraphStore())
    w.ingest("RBVM uses SQLite WAL mode for startup.")
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

from config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_KEY


@dataclass(frozen=True, slots=True)
class Triple:
    """A single subject-relation-object extraction."""

    subject: str
    subject_kind: str
    relation: str
    object: str
    object_kind: str
    confidence: float
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "subject_kind": self.subject_kind,
            "relation": self.relation,
            "object": self.object,
            "object_kind": self.object_kind,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


EXTRACTION_PROMPT = """You are a knowledge extraction engine. Given a conversation excerpt, extract structured triples.

Rules:
- Entities: concrete nouns (projects, technologies, people, concepts, bugs, preferences).
- Relations: action verbs or prepositions (uses, fixes, related_to, deploys_to, prefers, has_issue, caused_by).
- Confidence: 0.0-1.0 based on certainty.
- Output ONLY valid JSON. No markdown, no commentary, no code fences.

JSON format exactly:
{{
  "triples": [
    {{"subject": "...", "subject_kind": "project", "relation": "uses", "object": "...", "object_kind": "technology", "confidence": 0.9, "evidence": "exact quote from text"}}
  ]
}}

Conversation excerpt:
{}
"""


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers if present."""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _safe_parse_json(raw: str) -> dict[str, Any]:
    """Parse JSON, trying common LLM fence formats."""
    cleaned = _strip_markdown_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting the first {...} block
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def extract(
    text: str,
    *,
    model: str | None = None,
    url: str | None = None,
    api_key: str | None = None,
    timeout: int = 60,
) -> list[Triple]:
    """Call the LLM to extract triples from *text*.

    Returns empty list on any network or parse failure (non-fatal).
    """
    model = model or OLLAMA_MODEL
    url = url or OLLAMA_URL
    api_key = api_key or OLLAMA_KEY

    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "user", "content": EXTRACTION_PROMPT.format(text)}
            ],
            "temperature": 0.1,
            "max_tokens": 2000,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        # Network or top-level JSON failure — non-fatal
        print(f"[writer] API call failed: {exc}")
        return []

    # OpenAI-compatible response shape
    choices = data.get("choices", [])
    if not choices:
        print("[writer] No choices in LLM response")
        return []

    content = choices[0].get("message", {}).get("content", "")
    if not content:
        print("[writer] Empty content from LLM")
        return []

    try:
        parsed = _safe_parse_json(content)
    except json.JSONDecodeError as exc:
        print(f"[writer] JSON parse failed: {exc}")
        return []

    raw_triples = parsed.get("triples", [])
    triples: list[Triple] = []
    for t in raw_triples:
        try:
            triples.append(
                Triple(
                    subject=str(t.get("subject", "")).strip(),
                    subject_kind=str(t.get("subject_kind", "concept")).strip(),
                    relation=str(t.get("relation", "related_to")).strip(),
                    object=str(t.get("object", "")).strip(),
                    object_kind=str(t.get("object_kind", "concept")).strip(),
                    confidence=float(t.get("confidence", 0.5)),
                    evidence=str(t.get("evidence", "")).strip(),
                )
            )
        except (ValueError, TypeError) as exc:
            print(f"[writer] Skipping malformed triple {t}: {exc}")
            continue

    return triples


class Writer:
    """High-level writer that extracts triples and persists them to a GraphStore."""

    def __init__(self, graph_store: Any):
        self.store = graph_store

    def ingest(self, text: str, source: str = "conversation") -> list[dict[str, Any]]:
        """Extract triples from *text* and write them into the graph.

        Returns a list of dicts describing what was stored:
        [{"triple": Triple.to_dict(), "subject_id": int, "object_id": int, "edge_id": int}]
        """
        triples = extract(text)
        stored: list[dict[str, Any]] = []
        for tr in triples:
            sid = self.store.upsert_node(tr.subject, tr.subject_kind, source=source)
            oid = self.store.upsert_node(tr.object, tr.object_kind, source=source)
            eid = self.store.upsert_edge(
                sid,
                oid,
                tr.relation,
                confidence=tr.confidence,
                evidence=tr.evidence,
            )
            stored.append(
                {
                    "triple": tr.to_dict(),
                    "subject_id": sid,
                    "object_id": oid,
                    "edge_id": eid,
                }
            )
        return stored
