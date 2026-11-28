"""Where the itinerary draft cache keeps its drafts (app/agent/draft_cache.py).

One row per draft the itinerary agent wrote:

- `key`: the parts of the request that must match exactly, as JSON text
  (the route, month, pace...). Compared with `=`, using a btree index.
- `embedding`: the parts compared by meaning (the interests), as a
  `vector(1536)`. Compared with pgvector's `<=>`, like the long-term memory
  (app/memory_store.py, which explains the operators).
- `draft`: the days and notes, as written for the first trip (JSONB).
- `booking_words`: the hotel names, airlines and departure times that
  trip had booked, which the draft may mention.

The exact match comes first (`WHERE key = …`); only the few rows sharing
a key are compared by meaning. That's why there's no vector index here
either: the btree on `key` narrows it to a handful of rows.

`InMemoryDraftStore` does the same in Python, for the tests and for
`TRAVELMATE_STORE=memory`.
"""

import itertools
import json
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

from sqlalchemy import create_engine
from sqlalchemy import text as sql
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from app.embeddings import EMBEDDING_DIMENSIONS, cosine_similarity, vector_literal


@dataclass(frozen=True)
class CachedDraft:
    id: int
    # A DraftItinerary as JSON, dated for the trip it was written for.
    draft: dict
    booking_words: list[str]
    similarity: float


class DraftStore(Protocol):
    def add(
        self,
        key: str,
        soft_text: str,
        embedding: list[float],
        draft: dict,
        booking_words: list[str],
    ) -> int:
        """Keep a draft; returns its id."""
        ...

    def search(
        self, key: str, embedding: list[float], *, max_age_days: int, limit: int
    ) -> list[CachedDraft]:
        """Drafts with exactly this key, younger than `max_age_days`, nearest
        `embedding` first, each with its similarity."""
        ...

    def hit(self, draft_id: int) -> None:
        """Count one reuse."""
        ...


@dataclass
class _Row:
    id: int
    key: str
    soft_text: str
    embedding: list[float]
    draft: dict
    booking_words: list[str]
    created_at: float = field(default_factory=time.time)
    hits: int = 0


class InMemoryDraftStore:
    """Process-local and lost on restart, like the other in-memory stores."""

    def __init__(self) -> None:
        self._rows: dict[int, _Row] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def add(self, key, soft_text, embedding, draft, booking_words) -> int:
        with self._lock:
            row = _Row(next(self._ids), key, soft_text, list(embedding), draft,
                       list(booking_words))
            self._rows[row.id] = row
            return row.id

    def search(self, key, embedding, *, max_age_days, limit) -> list[CachedDraft]:
        oldest = time.time() - max_age_days * 86400
        with self._lock:
            rows = [r for r in self._rows.values() if r.key == key and r.created_at > oldest]
        scored = sorted(
            ((cosine_similarity(r.embedding, embedding), r) for r in rows),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [CachedDraft(r.id, r.draft, r.booking_words, s) for s, r in scored[:limit]]

    def hit(self, draft_id) -> None:
        with self._lock:
            if draft_id in self._rows:
                self._rows[draft_id].hits += 1


_SCHEMA = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"""
    CREATE TABLE IF NOT EXISTS itinerary_drafts (
        id             BIGSERIAL PRIMARY KEY,
        key            TEXT NOT NULL,
        soft_text      TEXT NOT NULL,
        embedding      vector({EMBEDDING_DIMENSIONS}) NOT NULL,
        draft          JSONB NOT NULL,
        booking_words  JSONB NOT NULL DEFAULT '[]',
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        hits           INTEGER NOT NULL DEFAULT 0,
        last_hit_at    TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_itinerary_drafts_key ON itinerary_drafts (key)",
)


class PgVectorDraftStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        with self._engine.begin() as conn:
            for statement in _SCHEMA:
                conn.execute(sql(statement))

    @classmethod
    def from_url(cls, database_url: str) -> "PgVectorDraftStore":
        return cls(create_engine(database_url))

    def add(self, key, soft_text, embedding, draft, booking_words) -> int:
        with self._engine.begin() as conn:
            return conn.execute(
                sql(
                    "INSERT INTO itinerary_drafts "
                    "(key, soft_text, embedding, draft, booking_words) "
                    "VALUES (:key, :soft_text, CAST(:embedding AS vector), "
                    "        CAST(:draft AS jsonb), CAST(:booking_words AS jsonb)) "
                    "RETURNING id"
                ),
                {
                    "key": key,
                    "soft_text": soft_text,
                    "embedding": vector_literal(embedding),
                    "draft": json.dumps(draft),
                    "booking_words": json.dumps(booking_words),
                },
            ).scalar_one()

    def search(self, key, embedding, *, max_age_days, limit) -> list[CachedDraft]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql(
                    "SELECT id, draft, booking_words, "
                    "       1 - (embedding <=> CAST(:query AS vector)) AS similarity "
                    "FROM itinerary_drafts "
                    "WHERE key = :key "
                    "  AND created_at > now() - make_interval(days => CAST(:days AS integer)) "
                    "ORDER BY embedding <=> CAST(:query AS vector) "
                    "LIMIT :limit"
                ),
                {"key": key, "query": vector_literal(embedding), "days": max_age_days,
                 "limit": limit},
            ).all()
        # JSONB comes back already parsed (psycopg).
        return [CachedDraft(r.id, r.draft, r.booking_words, float(r.similarity)) for r in rows]

    def hit(self, draft_id) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sql(
                    "UPDATE itinerary_drafts SET hits = hits + 1, last_hit_at = now() "
                    "WHERE id = :id"
                ),
                {"id": draft_id},
            )


@lru_cache
def get_draft_store() -> DraftStore:
    """Follows `TRAVELMATE_STORE`, like the trip store."""
    settings = get_settings()
    if settings.store == "postgres":
        return PgVectorDraftStore.from_url(settings.database_url)
    return InMemoryDraftStore()
