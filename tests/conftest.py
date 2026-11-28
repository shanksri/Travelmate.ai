import json
import os
from datetime import date

import httpx
import pytest

# Force safe defaults before any app module can call get_settings() and cache
# a Settings instance for the rest of the run. Without this, a developer's
# local .env (e.g. TRAVELMATE_STORE=postgres pointing at a real database) leaks
# into the test session — pydantic-settings reads .env directly, so it can't
# be avoided just by not exporting these as real environment variables.
# setdefault, not assignment: an intentional CI override still wins.
os.environ.setdefault("TRAVELMATE_STORE", "memory")
os.environ.setdefault("TRAVELMATE_PROVIDER", "mock")

# Same problem, different mechanism: app/providers/{aviationstack,tavily}.py
# call load_dotenv() at import time, which — unlike pydantic-settings — does
# write into the real os.environ. A developer's .env with LANGSMITH_TRACING=
# true would otherwise make LangGraph try to phone home to LangSmith with a
# real API key on every graph invocation in the test suite. Setting this
# first means load_dotenv()'s default no-override behavior leaves it alone.
os.environ.setdefault("LANGSMITH_TRACING", "false")

from app.models.itinerary import Itinerary, PlannedTrip, TripRequest  # noqa: E402
from app.providers.mock import MockTravelProvider  # noqa: E402


@pytest.fixture
def provider() -> MockTravelProvider:
    return MockTravelProvider()


@pytest.fixture
def trip_request() -> TripRequest:
    return TripRequest(
        start_date=date(2026, 4, 10),
        end_date=date(2026, 4, 13),
        travelers=2,
        destination="Lisbon, Portugal",
        origin="Boston, MA",
        budget=250_000,
        interests=["food", "history"],
        pace="balanced",
    )


def draft_itinerary_payload(request: TripRequest) -> dict:
    """What the itinerary agent itself returns: just days + notes. Flights and
    lodging are assembled separately from real search results, not by the
    LLM — see `DraftItinerary` and `build_itinerary_node`."""
    days = []
    for offset in range(request.nights + 1):
        day_date = date.fromordinal(request.start_date.toordinal() + offset)
        days.append(
            {
                "day": offset + 1,
                "date": day_date.isoformat(),
                "summary": f"Day {offset + 1}",
                "activities": [
                    {
                        "time": "09:00",
                        "title": "Walk the old town",
                        "description": "Morning stroll.",
                        "location": "Alfama",
                        "category": "sightseeing",
                        "estimated_cost": 2_000,
                    }
                ],
            }
        )
    return {"notes": ["Book the castle ahead."], "days": days}


def draft_itinerary_json(request: TripRequest, **overrides) -> str:
    return json.dumps(draft_itinerary_payload(request) | overrides)


def route_json(*stops: tuple[str, int], fly_into=None, fly_out_of=None) -> str:
    """A ROUTE_PLAN_SYSTEM answer, from (town, nights) pairs. Flies into
    the first town and out of the last unless told otherwise."""
    return json.dumps(
        {
            "stops": [{"city": city, "area": "", "nights": nights} for city, nights in stops],
            "fly_into": fly_into or stops[0][0],
            "fly_out_of": fly_out_of or stops[-1][0],
            "reasoning": "test route",
        }
    )


def sample_planned_trip(
    request: TripRequest,
    trip_id: str = "abc123",
    *,
    thread_id: str | None = None,
    version: int = 1,
    change_note: str | None = None,
    days: list | None = None,
) -> PlannedTrip:
    """A minimal but valid `PlannedTrip`, for tests that need one stored
    without running the whole agent graph. `thread_id` defaults to `trip_id`,
    which is what a freshly planned (never revised) trip looks like."""
    return PlannedTrip(
        id=trip_id,
        thread_id=thread_id or trip_id,
        version=version,
        change_note=change_note,
        request=request,
        itinerary=Itinerary(
            destination=request.destination or "Lisbon, Portugal",
            start_date=request.start_date,
            end_date=request.end_date,
            travelers=request.travelers,
            days=days or [],
        ),
        summary="A short stay.",
    )


class BlockedNetworkCall(RuntimeError):
    """A test tried to reach the network without mocking httpx first."""


@pytest.fixture(autouse=True)
def _fresh_flight_cache():
    """The flight cache is a process-wide singleton; without this, one test's
    cached search would answer the next test's identical one."""
    from app.providers.flight_cache import get_flight_cache

    get_flight_cache.cache_clear()
    yield
    get_flight_cache.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_agent_memory():
    """The checkpointer holding the revision agent's memory is a process-wide
    singleton too: without this, one test's changes to trip "v1" would be
    remembered when the next test revises its own trip "v1"."""
    from app.agent.memory import get_checkpointer

    get_checkpointer.cache_clear()
    yield
    get_checkpointer.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_long_term_memory():
    """The long-term memory's store is a process-wide singleton as well."""
    from app.agent.long_term_memory import get_long_term_memory
    from app.memory_store import get_memory_store

    get_memory_store.cache_clear()
    get_long_term_memory.cache_clear()
    yield
    get_memory_store.cache_clear()
    get_long_term_memory.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_usage_ledger():
    """The usage ledger is a process-wide singleton too."""
    from app.usage_store import get_usage_store

    get_usage_store.cache_clear()
    yield
    get_usage_store.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_draft_cache():
    """And so is the itinerary draft cache's store."""
    from app.agent.draft_cache import get_draft_cache
    from app.draft_store import get_draft_store

    get_draft_store.cache_clear()
    get_draft_cache.cache_clear()
    yield
    get_draft_store.cache_clear()
    get_draft_cache.cache_clear()


_STOPWORDS = {"a", "an", "and", "the", "in", "of", "on", "to", "for", "from", "or", "no", "at"}


class FakeEmbedder:
    """Stands in for `OpenAIEmbedder`: each text becomes a bag of its words,
    hashed into 256 numbers. Texts sharing words point the same way; texts
    sharing none are at similarity 0. Crude, but it lets a test say "these
    two are similar" by giving them words in common."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        import re
        import zlib

        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            vector = [0.0] * 256
            for word in re.findall(r"[a-z]+", text.lower()):
                if word not in _STOPWORDS:
                    vector[zlib.crc32(word.encode()) % 256] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture(autouse=True)
def _instant_retries_and_closed_breakers(monkeypatch):
    """Live sources retry with real waits (1 s, then 3 s) and keep a
    process-wide circuit breaker. Tests don't wait, and each starts with the
    breaker closed, so one test's failures can't skip the next test's search."""
    from app.providers import google_flights, google_hotels
    from app.providers.resilience import CircuitBreaker

    for source in (google_flights, google_hotels):
        monkeypatch.setattr(source, "RETRY_DELAYS", (0, 0))
        monkeypatch.setattr(source, "breaker", CircuitBreaker(source.PROVIDER))


@pytest.fixture(autouse=True)
def _block_real_network_calls(monkeypatch):
    """app/providers/aviationstack.py and tavily.py call load_dotenv() at
    import time, so real API keys are sitting in os.environ during every test
    run. A test that forgets to mock httpx would otherwise silently spend real
    API quota — fail loudly instead.

    Patches the top-level httpx.get/post convenience functions our fetch
    clients call, not httpx.Client's instance methods — so FastAPI's
    TestClient (which drives requests through its own Client instance) is
    unaffected.

    The `mcp` SDK (app/providers/tavily_mcp.py) ships its own vendored HTTP
    client under a genuinely separate package name, `httpx2` — not an alias
    for `httpx` — so it needs its own block here; patching `httpx.get`/`post`
    above does not touch it.
    """

    def _blocked(*args, **kwargs):
        raise BlockedNetworkCall("A test attempted a real httpx.get/post call — mock it.")

    monkeypatch.setattr("httpx.get", _blocked)
    monkeypatch.setattr("httpx.post", _blocked)

    try:
        import httpx2
    except ImportError:
        pass
    else:
        monkeypatch.setattr(httpx2, "get", _blocked)
        monkeypatch.setattr(httpx2, "post", _blocked)

        # MCP sessions don't use the get/post helpers: the SDK sends through
        # httpx2.AsyncClient. Blocking only the helpers let three tests reach
        # the real Google Maps once calls moved onto the shared MCP runtime.
        # Only the async client is blocked: Starlette's TestClient subclasses
        # the sync httpx2.Client, so blocking that would break every API test.
        async def _blocked_async_send(*args, **kwargs):
            raise BlockedNetworkCall("A test attempted a real MCP/httpx2 request — mock it.")

        monkeypatch.setattr(httpx2.AsyncClient, "send", _blocked_async_send)


@pytest.fixture(autouse=True)
def _offline_mcp_runtime():
    """Every test gets its own MCP runtime whose connector refuses to open a
    session, so a provider call a test forgot to mock fails loudly instead of
    reaching a real server. Also keeps one test's sessions from leaking into
    the next."""
    from contextlib import asynccontextmanager

    from app.providers import mcp_runtime

    @asynccontextmanager
    async def _refuse(url, headers):
        raise BlockedNetworkCall(f"A test attempted a real MCP session to {url} — mock it.")
        yield  # pragma: no cover - never reached

    previous = mcp_runtime._runtime
    runtime = mcp_runtime.McpRuntime(connector=_refuse)
    mcp_runtime._runtime = runtime
    yield runtime
    mcp_runtime._runtime = previous
    runtime.close()


class FakeHTTPResponse:
    """Stands in for an `httpx.Response` returned by a mocked get/post."""

    def __init__(self, json_data: dict, status_code: int = 200) -> None:
        self._json = json_data
        self.status_code = status_code
        self.text = json.dumps(json_data)

    def json(self) -> dict:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=self)


class FakeMCPTextBlock:
    """Stands in for an `mcp.types.TextContent` block."""

    def __init__(self, text: str) -> None:
        self.text = text


class FakeMCPToolResult:
    """Stands in for the `CallToolResult` an MCP `call_tool` returns —
    used to mock `app.providers.tavily_mcp._call_tool` without a real
    server round trip."""

    def __init__(
        self,
        json_data: dict | None = None,
        *,
        is_error: bool = False,
        structured: dict | None = None,
    ) -> None:
        self.is_error = is_error
        self.content = [FakeMCPTextBlock(json.dumps(json_data))] if json_data is not None else []
        self.structured_content = structured


class FakeLLM:
    """A scripted stand-in for `app.agent.llm.LLM`.

    Responses can be queued generically (consumed in call order) or targeted
    at one agent by a substring of its system prompt — the latter is what lets
    a single fake drive the whole graph without caring what order the parallel
    flight/hotel nodes happen to run in.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        by_system: dict[str, list[str]] | None = None,
    ) -> None:
        self._queue = list(responses or [])
        self._by_system = {key: list(value) for key, value in (by_system or {}).items()}
        self.calls: list[dict] = []

    def by_system_queues(self) -> dict[str, list[str]]:
        """A copy of what's still scripted per system prompt, for building
        another fake (a subclass) with the same answers."""
        return {key: list(queue) for key, queue in self._by_system.items()}

    def complete(
        self, *, system: str, user: str, json_mode: bool = False, schema=None
    ) -> str:
        self.calls.append(
            {"system": system, "user": user, "json_mode": json_mode, "schema": schema}
        )

        for key, queue in self._by_system.items():
            if key in system:
                if not queue:
                    raise AssertionError(f"FakeLLM ran out of responses for {key!r}")
                return queue.pop(0)

        if not self._queue:
            raise AssertionError("FakeLLM ran out of scripted responses")
        return self._queue.pop(0)
