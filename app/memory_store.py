"""Where the long-term memory keeps its facts: one row per fact, with its
embedding, owned by an anonymous traveller id (app/agent/long_term_memory.py).

`PgVectorMemoryStore` is Postgres with the pgvector extension (db/Dockerfile),
written as plain SQL so every step of the search can be read:

- `embedding vector(1536)` holds the numbers text-embedding-3-small returns.
- `a <=> b` is pgvector's cosine *distance*: 0 for the same direction, 2 for
  opposite. `1 - (a <=> b)` is the cosine similarity the rest of the code
  talks in (1 = same meaning, around 0 = unrelated).
- `ORDER BY embedding <=> :query LIMIT k` is the nearest-neighbour search.

There's no vector index (HNSW or IVFFlat). Every search is for one
traveller, whose few dozen rows the `traveller_id` index finds; comparing
the query with each of them is fast, and exact. An approximate index would
also filter *after* searching: with `WHERE traveller_id = …` it can return
fewer than k rows even when more match (pgvector 0.8's iterative scans
soften that). Worth knowing before adding one for a search across everyone.

`InMemoryMemoryStore` does the same in Python, for the tests and for
`TRAVELMATE_STORE=memory`.
"""

import itertools
import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol

from sqlalchemy import create_engine
from sqlalchemy import text as sql
from sqlalchemy.engine import Engine

from app.core.config import get_settings

# What text-embedding-3-small returns, and the size of the database column.
EMBEDDING_DIMENSIONS = 1536

# "preference": how the traveller likes to travel, on any trip.
# "place": something about one place: been, loved, disliked, wants to go.
MemoryKind = Literal["preference", "place"]


@dataclass(frozen=True)
class Memory:
    id: int
    kind: MemoryKind
    text: str
    # Cosine similarity to the vector that found it. None when it wasn't
    # found by a search.
    similarity: float | None = None


class MemoryStore(Protocol):
    def add(
        self,
        traveller_id: str,
        kind: MemoryKind,
        text: str,
        embedding: list[float],
        source: str,
    ) -> int:
        """Store a new fact; returns its id. `source` is the traveller's
        words it was taken from."""
        ...

    def search(
        self,
        traveller_id: str,
        embedding: list[float],
        *,
        kind: MemoryKind | None = None,
        limit: int = 5,
    ) -> list[Memory]:
        """This traveller's facts nearest `embedding`, most similar first,
        each with its similarity."""
        ...

    def recent(self, traveller_id: str, *, kind: MemoryKind, limit: int) -> list[Memory]:
        """This traveller's facts of one kind, the most recently seen first."""
        ...

    def seen_again(self, traveller_id: str, memory_id: int) -> None:
        """The same fact said again: count it and make it the most recent."""
        ...

    def forget(self, traveller_id: str, ids: list[int]) -> int:
        """Delete these facts, only if they're this traveller's. Returns how
        many were deleted."""
        ...

    def list_all(self, traveller_id: str) -> list[Memory]:
        """Every fact about this traveller, oldest first."""
        ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0


@dataclass
class _Row:
    id: int
    traveller_id: str
    kind: MemoryKind
    text: str
    embedding: list[float]
    source: str
    last_seen: int
    times_seen: int = 1


class InMemoryMemoryStore:
    """Process-local and lost on restart, like `InMemoryTripStore`."""

    def __init__(self) -> None:
        self._rows: dict[int, _Row] = {}
        self._ids = itertools.count(1)
        # A counter, not the time: two facts saved in the same instant still
        # have an order.
        self._clock = itertools.count(1)
        self._lock = threading.Lock()

    def add(self, traveller_id, kind, text, embedding, source) -> int:
        with self._lock:
            row = _Row(next(self._ids), traveller_id, kind, text, list(embedding), source,
                       next(self._clock))
            self._rows[row.id] = row
            return row.id

    def search(self, traveller_id, embedding, *, kind=None, limit=5) -> list[Memory]:
        with self._lock:
            rows = [r for r in self._rows.values() if r.traveller_id == traveller_id
                    and (kind is None or r.kind == kind)]
        scored = [(cosine_similarity(r.embedding, embedding), r) for r in rows]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [Memory(r.id, r.kind, r.text, similarity) for similarity, r in scored[:limit]]

    def recent(self, traveller_id, *, kind, limit) -> list[Memory]:
        with self._lock:
            rows = [r for r in self._rows.values()
                    if r.traveller_id == traveller_id and r.kind == kind]
        rows.sort(key=lambda r: r.last_seen, reverse=True)
        return [Memory(r.id, r.kind, r.text) for r in rows[:limit]]

    def seen_again(self, traveller_id, memory_id) -> None:
        with self._lock:
            row = self._rows.get(memory_id)
            if row is not None and row.traveller_id == traveller_id:
                row.times_seen += 1
                row.last_seen = next(self._clock)

    def forget(self, traveller_id, ids) -> int:
        with self._lock:
            mine = [i for i in ids if i in self._rows
                    and self._rows[i].traveller_id == traveller_id]
            for memory_id in mine:
                del self._rows[memory_id]
            return len(mine)

    def list_all(self, traveller_id) -> list[Memory]:
        with self._lock:
            rows = sorted((r for r in self._rows.values() if r.traveller_id == traveller_id),
                          key=lambda r: r.id)
        return [Memory(r.id, r.kind, r.text) for r in rows]

    def times_seen(self, memory_id: int) -> int:
        """For tests: how often a fact has been said."""
        with self._lock:
            return self._rows[memory_id].times_seen


# Run once at startup. Each statement is safe to run again.
_SCHEMA = (
    # The extension adds the `vector` type and the `<=>` operator.
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"""
    CREATE TABLE IF NOT EXISTS traveller_memories (
        id            BIGSERIAL PRIMARY KEY,
        traveller_id  TEXT NOT NULL,
        kind          TEXT NOT NULL CHECK (kind IN ('preference', 'place')),
        text          TEXT NOT NULL,
        embedding     vector({EMBEDDING_DIMENSIONS}) NOT NULL,
        source        TEXT NOT NULL DEFAULT '',
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        times_seen    INTEGER NOT NULL DEFAULT 1
    )
    """,
    # Every query below is for one traveller (and usually one kind).
    "CREATE INDEX IF NOT EXISTS ix_traveller_memories_traveller "
    "ON traveller_memories (traveller_id, kind)",
)


def _vector(embedding: list[float]) -> str:
    """pgvector's text form, '[0.1,-0.2,…]', for `CAST(:x AS vector)`. Sent
    as text so no extra Python package is needed to talk to the column."""
    return "[" + ",".join(str(float(x)) for x in embedding) + "]"


class PgVectorMemoryStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        with self._engine.begin() as conn:
            for statement in _SCHEMA:
                conn.execute(sql(statement))

    @classmethod
    def from_url(cls, database_url: str) -> "PgVectorMemoryStore":
        return cls(create_engine(database_url))

    def add(self, traveller_id, kind, text, embedding, source) -> int:
        with self._engine.begin() as conn:
            return conn.execute(
                sql(
                    "INSERT INTO traveller_memories (traveller_id, kind, text, embedding, source) "
                    "VALUES (:traveller, :kind, :text, CAST(:embedding AS vector), :source) "
                    "RETURNING id"
                ),
                {"traveller": traveller_id, "kind": kind, "text": text,
                 "embedding": _vector(embedding), "source": source},
            ).scalar_one()

    def search(self, traveller_id, embedding, *, kind=None, limit=5) -> list[Memory]:
        # Ordered by the distance itself, not the similarity column: that's
        # the form a vector index can serve, should one be added.
        statement = (
            "SELECT id, kind, text, "
            "       1 - (embedding <=> CAST(:query AS vector)) AS similarity "
            "FROM traveller_memories "
            "WHERE traveller_id = :traveller"
            + (" AND kind = :kind" if kind else "")
            + " ORDER BY embedding <=> CAST(:query AS vector) "
            "LIMIT :limit"
        )
        params = {"traveller": traveller_id, "query": _vector(embedding), "limit": limit}
        if kind:
            params["kind"] = kind
        with self._engine.connect() as conn:
            rows = conn.execute(sql(statement), params).all()
        return [Memory(r.id, r.kind, r.text, float(r.similarity)) for r in rows]

    def recent(self, traveller_id, *, kind, limit) -> list[Memory]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql(
                    "SELECT id, kind, text FROM traveller_memories "
                    "WHERE traveller_id = :traveller AND kind = :kind "
                    "ORDER BY last_seen_at DESC, id DESC LIMIT :limit"
                ),
                {"traveller": traveller_id, "kind": kind, "limit": limit},
            ).all()
        return [Memory(r.id, r.kind, r.text) for r in rows]

    def seen_again(self, traveller_id, memory_id) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sql(
                    "UPDATE traveller_memories "
                    "SET times_seen = times_seen + 1, last_seen_at = now() "
                    "WHERE id = :id AND traveller_id = :traveller"
                ),
                {"id": memory_id, "traveller": traveller_id},
            )

    def forget(self, traveller_id, ids) -> int:
        if not ids:
            return 0
        with self._engine.begin() as conn:
            return conn.execute(
                sql(
                    "DELETE FROM traveller_memories "
                    "WHERE traveller_id = :traveller AND id = ANY(:ids)"
                ),
                {"traveller": traveller_id, "ids": list(ids)},
            ).rowcount

    def list_all(self, traveller_id) -> list[Memory]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql(
                    "SELECT id, kind, text FROM traveller_memories "
                    "WHERE traveller_id = :traveller ORDER BY id"
                ),
                {"traveller": traveller_id},
            ).all()
        return [Memory(r.id, r.kind, r.text) for r in rows]


@lru_cache
def get_memory_store() -> MemoryStore:
    """Follows `TRAVELMATE_STORE`, like the trip store."""
    settings = get_settings()
    if settings.store == "postgres":
        return PgVectorMemoryStore.from_url(settings.database_url)
    return InMemoryMemoryStore()
