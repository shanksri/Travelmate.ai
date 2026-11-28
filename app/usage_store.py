"""The usage ledger: one row for every OpenAI call, with its tokens and cost
(written by app/usage.py).

A row says which run made the call (`job:…` for a plan from the page,
`revision:…` for a change, `memory:…` for the long-term memory, `plan:…`
for the other planning endpoints; empty outside any), which step of the
graph, which model, the tokens, and what that cost in US dollars at the
time. The trip a run produced is filled in once it's saved, so a trip's
cost to plan is one query:

    SELECT step, model, sum(input_tokens), sum(output_tokens), sum(cost_usd)
    FROM llm_usage WHERE trip_id = '…' GROUP BY step, model;

The cost is worked out when the call is made and stored, so a later price
change doesn't rewrite history; the tokens are kept too, to recompute it.

`InMemoryUsageStore` keeps the same rows in a list, for the tests and for
`TRAVELMATE_STORE=memory`.
"""

import threading
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal, Protocol

from sqlalchemy import create_engine
from sqlalchemy import text as sql
from sqlalchemy.engine import Engine

from app.core.config import get_settings


@dataclass(frozen=True)
class UsageRow:
    run: str | None
    step: str
    model: str
    kind: Literal["chat", "embedding"]
    input_tokens: int
    # The part of `input_tokens` OpenAI served from its prompt cache, billed
    # at a lower rate (automatic for prompts over 1,024 tokens).
    cached_input_tokens: int
    output_tokens: int
    # None when the model has no price in app/usage.py's table.
    cost_usd: float | None
    trip_id: str | None = None


class UsageStore(Protocol):
    def add(self, row: UsageRow) -> None: ...

    def for_run(self, run: str) -> list[UsageRow]:
        """Every call one run made, oldest first."""
        ...

    def attach_trip(self, run: str, trip_id: str) -> None:
        """Record the trip a run produced on that run's rows."""
        ...


class InMemoryUsageStore:
    def __init__(self) -> None:
        self.rows: list[UsageRow] = []
        self._lock = threading.Lock()

    def add(self, row) -> None:
        with self._lock:
            self.rows.append(row)

    def for_run(self, run) -> list[UsageRow]:
        with self._lock:
            return [row for row in self.rows if row.run == run]

    def attach_trip(self, run, trip_id) -> None:
        with self._lock:
            self.rows = [
                replace(row, trip_id=trip_id) if row.run == run and row.trip_id is None else row
                for row in self.rows
            ]


_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS llm_usage (
        id                   BIGSERIAL PRIMARY KEY,
        created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
        run                  TEXT,
        trip_id              TEXT,
        step                 TEXT NOT NULL,
        model                TEXT NOT NULL,
        kind                 TEXT NOT NULL CHECK (kind IN ('chat', 'embedding')),
        input_tokens         INTEGER NOT NULL,
        cached_input_tokens  INTEGER NOT NULL DEFAULT 0,
        output_tokens        INTEGER NOT NULL DEFAULT 0,
        -- 10 places: one embedding call can cost $0.0000002.
        cost_usd             NUMERIC(16, 10)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_llm_usage_run ON llm_usage (run)",
    "CREATE INDEX IF NOT EXISTS ix_llm_usage_trip ON llm_usage (trip_id)",
)

_COLUMNS = (
    "run, trip_id, step, model, kind, input_tokens, cached_input_tokens, output_tokens, cost_usd"
)


class PgUsageStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        with self._engine.begin() as conn:
            for statement in _SCHEMA:
                conn.execute(sql(statement))

    @classmethod
    def from_url(cls, database_url: str) -> "PgUsageStore":
        return cls(create_engine(database_url))

    def add(self, row) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sql(
                    f"INSERT INTO llm_usage ({_COLUMNS}) VALUES (:run, :trip_id, :step, "
                    ":model, :kind, :input_tokens, :cached_input_tokens, :output_tokens, "
                    ":cost_usd)"
                ),
                row.__dict__,
            )

    def for_run(self, run) -> list[UsageRow]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql(f"SELECT {_COLUMNS} FROM llm_usage WHERE run = :run ORDER BY id"),
                {"run": run},
            ).all()
        return [
            UsageRow(
                run=r.run, step=r.step, model=r.model, kind=r.kind,
                input_tokens=r.input_tokens, cached_input_tokens=r.cached_input_tokens,
                output_tokens=r.output_tokens,
                # NUMERIC comes back as a Decimal.
                cost_usd=None if r.cost_usd is None else float(r.cost_usd),
                trip_id=r.trip_id,
            )
            for r in rows
        ]

    def attach_trip(self, run, trip_id) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                sql(
                    "UPDATE llm_usage SET trip_id = :trip_id "
                    "WHERE run = :run AND trip_id IS NULL"
                ),
                {"run": run, "trip_id": trip_id},
            )


@lru_cache
def get_usage_store() -> UsageStore:
    """Follows `TRAVELMATE_STORE`, like the trip store."""
    settings = get_settings()
    if settings.store == "postgres":
        return PgUsageStore.from_url(settings.database_url)
    return InMemoryUsageStore()
