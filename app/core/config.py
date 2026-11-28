"""Application settings, loaded from the environment or a local .env file."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="TRAVELMATE_", extra="ignore"
    )

    # The OpenAI model every agent node reasons with. Must support JSON mode
    # (response_format={"type": "json_object"}) — the itinerary agent depends
    # on it; plain "gpt-4" does not support it and fails with a 400.
    model: str = "gpt-4o-mini"

    # Revisions only (app/agent/reviser.py). Fitting a new place into a
    # finished route means judging travel distances, which gpt-4o-mini gets
    # wrong: it agreed to "3 days in Ladakh" on a Kochi trip by leaving the
    # traveller in Leh on departure day. gpt-4o declined it correctly. Same
    # JSON-mode requirement as `model`.
    revise_model: str = "gpt-4o"

    # The route planner only (app/agent/route_plan.py): which towns to sleep
    # in, for how many nights, and which airports to use. gpt-4o-mini split
    # "Kerala and Tamil Nadu" unevenly and doubled back; the answer is a few
    # lines, so the stronger model costs a fraction of a cent per trip.
    route_model: str = "gpt-4o"
    temperature: float = 0.3

    # OpenAI's JSON mode guarantees syntactically valid JSON *except* when the
    # response gets cut off by hitting this ceiling mid-generation — a longer
    # or packed-pace itinerary can genuinely need more than a few thousand
    # tokens. 16000 leaves real headroom under gpt-4o-mini's 16384-token cap
    # without changing cost: OpenAI bills by tokens actually generated, not
    # this ceiling.
    max_tokens: int = 16000

    # How many times the itinerary agent may retry after a schema-invalid
    # response before the run fails outright.
    max_itinerary_retries: int = 2

    # OpenAI tokens (in and out) one plan or one revision may spend
    # (app/usage.py). A call that would likely pass it isn't sent, and the
    # plan stops with an error instead. In the evals a five-day trip used
    # 7,000-12,500 tokens and a revision up to about 15,000; one itinerary
    # attempt for the longest trip can reach 20,000 (max_tokens out). So a
    # normal trip keeps all its retries, and the longest stops after two
    # attempts rather than paying for a third. 0 turns it off.
    plan_token_budget: int = 50_000

    # "mock" serves deterministic travel data so the agent runs without any
    # third-party keys. "live" swaps in real provider clients.
    provider: Literal["mock", "live"] = "mock"

    # "memory" needs no setup and is what the tests run against. "postgres"
    # persists trips across restarts — see docker-compose.yml for a ready-made
    # Postgres service, and app/store.py for the SqlTripStore it talks to.
    store: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql+psycopg://travelmate:travelmate@localhost:5433/travelmate"

    # How long a live flight search is reused before searching again. Every
    # search spends SerpApi quota (100/month on the free plan), so re-planning
    # the same route and date within this window costs nothing. 0 disables it.
    flight_cache_ttl_hours: float = 6.0

    # How long a search is kept after it stops being fresh, as a fallback
    # for when the live search fails: shown labelled with its age rather
    # than showing nothing. See app/providers/resilience.py.
    stale_cache_hours: float = 48.0

    # Long-term memory (app/agent/long_term_memory.py). The model that turns
    # each remembered fact, and each request, into a vector. Its vectors must
    # be 1536 numbers long, the size of the database column
    # (app/memory_store.py) — any text-embedding-3 model can be asked for that.
    embedding_model: str = "text-embedding-3-small"

    # How similar (cosine, -1 to 1) a remembered place must be to a new
    # request to be recalled for it. Not yet tuned against real requests:
    # every recall logs each place's score, kept or not, to tune it from.
    memory_min_similarity: float = 0.35

    # The itinerary draft cache (app/agent/draft_cache.py): reuse the days
    # written for an earlier request that means the same. How many days a
    # draft can be reused for (places close, openings change); 0 turns the
    # cache off.
    draft_cache_days: int = 30
    # How similar (cosine) the interests must be for a draft to be reused;
    # everything else must match exactly. Not yet tuned against real
    # requests: every lookup logs its scores.
    draft_cache_min_similarity: float = 0.9

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
