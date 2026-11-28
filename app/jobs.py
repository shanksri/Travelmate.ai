"""Background jobs that run the ask graph and record what happens, step by
step, for the page to stream.

`POST /jobs` starts one and returns its id at once; `GET /jobs/{id}/events`
streams its events (app/api/routes/jobs.py). The job runs in its own thread,
independent of any connection: closing the tab doesn't stop it, the trip is
saved when it's ready, and reconnecting — a reload with the job id in the
page URL — replays every event so far and carries on from there.

Events, in the order a trip produces them (each a dict with a `type`):

    status      {"stage", "state", "message"}   a step starting or finishing
    intent      {"kind"}               trip, places or route
    stops       {"route"}              the towns and airports (RoutePlan)
    flights     {"outbound_options", "return_options",
                 "outbound_source", "return_source"}
    hotels      {"stays"}              one HotelStay per town
    day         {"day"}                one day, as soon as the AI finishes it
    days_reset  {}                     an attempt was rejected; days restart
    trip        {"trip"}               the finished trip, already saved
    city        {"city"}               one city's places (CityPlaces)
    places      {"places"}             a places answer
    route       {"route"}              a route answer
    error       {"status", "detail"}   what went wrong, as the API would say
    cancelled   {"trip_saved"}         stopped by the traveller
    done        {}                     always last

Stopping: `Job.cancel()` (`DELETE /jobs/{id}`) sets the job's `stop` flag.
The run checks it between graph steps, and the steps check it themselves
through the graph's config (app/agent/events.py), so a stop takes effect
within about a second. Calls already sent finish; nothing after them runs,
and nothing is saved unless the trip was already.

Jobs live in this process only: a server restart forgets them (a saved trip
stays saved). Finished jobs are forgotten after `JOB_TTL_SECONDS`.
"""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic_core import to_jsonable_python

from app.agent.events import JobCancelled
from app.agent.graph import build_ask_graph
from app.agent.state import PageChoices, initial_ask_state
from app.api.errors import describe_error
from app.usage import attach_trip, log_summary, usage_scope

logger = logging.getLogger(__name__)

JOB_TTL_SECONDS = 3600


@dataclass
class Job:
    id: str
    created: float = field(default_factory=time.time)
    events: list[dict] = field(default_factory=list)
    done: bool = False
    # Set by `cancel`; the run stops at its next check.
    stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def cancel(self) -> bool:
        """Ask the run to stop. False if it had already finished."""
        with self._lock:
            if self.done:
                return False
            self.stop.set()
            return True

    def add(self, event: dict) -> None:
        jsonable = to_jsonable_python(event)
        with self._lock:
            self.events.append(jsonable)
            if jsonable.get("type") == "done":
                self.done = True

    def since(self, index: int) -> tuple[list[dict], bool]:
        """Events from `index` on, and whether the job has finished."""
        with self._lock:
            return list(self.events[index:]), self.done


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self) -> Job:
        job = Job(id=uuid.uuid4().hex[:16])
        now = time.time()
        with self._lock:
            for old in [j for j in self._jobs.values() if now - j.created > JOB_TTL_SECONDS]:
                if old.done:
                    del self._jobs[old.id]
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)


registry = JobRegistry()


def _events_for(step: str, update: dict) -> list[dict]:
    """The events a finished graph step means for the page. Steps that report
    progress as they go (days, cities) emit their own events instead."""
    if step == "flight_agent":
        results = update.get("flight_results") or {}
        return [
            {
                "type": "flights",
                "outbound_options": results.get("outbound_options", []),
                "return_options": results.get("return_options", []),
                "outbound_source": results.get("outbound_source"),
                "return_source": results.get("return_source"),
            }
        ]
    if step == "plan_route":
        return [{"type": "stops", "route": update["route_plan"]}]
    if step == "hotel_agent":
        results = update.get("hotel_results") or {}
        return [{"type": "hotels", "stays": results.get("stays", [])}]
    if step == "package_trip":
        return [{"type": "trip", "trip": update["trip"]}]
    if step == "places":
        return [{"type": "places", "places": update["places"]}]
    if step == "route":
        return [{"type": "route", "route": update["route"]}]
    return []


def run_ask(
    job: Job,
    prompt: str,
    choices: PageChoices,
    *,
    provider,
    llm,
    max_itinerary_retries: int,
    save_trip: Callable,
    route_model: str | None = None,
    memory=None,
    traveller_id: str | None = None,
    draft_cache=None,
    token_budget: int | None = None,
) -> None:
    """Stream the ask graph into `job`. Never raises: a failure becomes an
    `error` event, and the job always ends with `done`.

    Every OpenAI call the run makes is recorded as `job:<id>`
    (app/usage.py), and the saved trip is noted on those rows. With a
    `token_budget`, a call that would take the run past it isn't sent, and
    the job ends with an error instead."""
    run = f"job:{job.id}"
    with usage_scope(run, token_budget=token_budget):
        _stream_ask(job, prompt, choices, provider=provider, llm=llm,
                    max_itinerary_retries=max_itinerary_retries, save_trip=save_trip,
                    route_model=route_model, memory=memory, traveller_id=traveller_id,
                    draft_cache=draft_cache, run=run)
    log_summary(run)


def _stream_ask(job, prompt, choices, *, provider, llm, max_itinerary_retries, save_trip,
                route_model, memory, traveller_id, draft_cache, run) -> None:
    graph = build_ask_graph(
        provider, llm, max_itinerary_retries, route_model, memory, draft_cache
    )
    trip_saved = False
    # subgraphs=True, or the events an agent's own subgraph emits (the
    # itinerary agent's days) never reach the stream. The stop flag rides
    # in the config, where every step can see it.
    steps = graph.stream(
        initial_ask_state(prompt, choices, traveller_id),
        {"configurable": {"cancel": job.stop}},
        stream_mode=["updates", "custom"],
        subgraphs=True,
    )
    try:
        for namespace, mode, chunk in steps:
            if job.stop.is_set():
                raise JobCancelled()
            if mode == "custom":
                job.add(chunk)
                continue
            if namespace:
                continue  # a step inside a subgraph; the page hears its parent step
            for step, update in chunk.items():
                if step == "package_trip":
                    # Saved before it's announced, so a page that reloads on
                    # the `trip` event finds it in the store.
                    save_trip(update["trip"])
                    trip_saved = True
                    attach_trip(run, update["trip"].id)
                for event in _events_for(step, update or {}):
                    job.add(event)
    except JobCancelled:
        logger.info("job %s stopped by the traveller", job.id)
        job.add({"type": "cancelled", "trip_saved": trip_saved})
    except Exception as exc:
        described = describe_error(exc)
        if described is None:
            logger.exception("job %s failed", job.id)
            described = (500, f"Something went wrong: {exc}")
        job.add({"type": "error", "status": described[0], "detail": described[1]})
    finally:
        # Ends the graph run: steps not yet started never start. One still
        # running finishes its current call first, and then stops at its
        # next check.
        steps.close()
        job.add({"type": "done"})


def start_ask_job(prompt: str, choices: PageChoices, traveller_id: str | None = None) -> Job:
    """Start the ask graph for `prompt` on a background thread.

    With a `traveller_id`, the plan recalls what long-term memory knows about
    the traveller, and once the trip is saved, what the prompt says about
    them is remembered for next time (app/agent/long_term_memory.py).

    The days may be reused from an earlier request that means the same
    (app/agent/draft_cache.py)."""
    from app.agent.draft_cache import get_draft_cache
    from app.agent.long_term_memory import get_long_term_memory, remember_in_background
    from app.agent.planner import _build_llm
    from app.core.config import get_settings
    from app.providers import get_provider
    from app.store import get_store

    settings = get_settings()
    store = get_store()
    memory = get_long_term_memory() if traveller_id else None

    def save_trip(trip) -> None:
        store.save(trip)
        remember_in_background(traveller_id, prompt, trip, memory)

    job = registry.create()
    thread = threading.Thread(
        target=run_ask,
        args=(job, prompt, choices),
        kwargs={
            "provider": get_provider(),
            "llm": _build_llm(settings),
            "max_itinerary_retries": settings.max_itinerary_retries,
            "save_trip": save_trip,
            "route_model": settings.route_model,
            "memory": memory,
            "traveller_id": traveller_id,
            "draft_cache": get_draft_cache(),
            "token_budget": settings.plan_token_budget,
        },
        name=f"job-{job.id}",
        daemon=True,
    )
    thread.start()
    return job
