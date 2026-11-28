import logging
import uuid
from collections.abc import Callable

from fastapi import APIRouter, HTTPException, status

from app.agent.long_term_memory import remember_in_background
from app.agent.planner import plan_trip, plan_trip_from_prompt
from app.agent.prompt_parser import PromptParseError
from app.agent.reviser import revise_trip
from app.api.errors import run_translating_errors
from app.api.schemas import (
    PlanFromPromptRequest,
    PlanTripRequest,
    PlanTripResponse,
    ReviseTripRequest,
    TravellerId,
    TripHistoryResponse,
    TripListResponse,
)
from app.core.config import get_settings
from app.models.itinerary import PlannedTrip
from app.store import get_store
from app.usage import attach_trip, log_summary, usage_scope

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/trips", tags=["trips"])


def _run(planning_call: Callable[[], PlannedTrip], kind: str = "plan") -> PlanTripResponse:
    """Shared plumbing for the entry points below: run the call, translate
    the ways it can fail into HTTP errors, save what succeeds. Its OpenAI
    calls are recorded as one run, `<kind>:<id>` (app/usage.py), with the
    per-plan token budget."""
    run = f"{kind}:{uuid.uuid4().hex[:12]}"
    try:
        with usage_scope(run, token_budget=get_settings().plan_token_budget):
            trip = run_translating_errors(planning_call)
        get_store().save(trip)
        attach_trip(run, trip.id)
        return PlanTripResponse(trip=trip)
    finally:
        log_summary(run)


@router.post("/plan", response_model=PlanTripResponse)
def create_plan(payload: PlanTripRequest) -> PlanTripResponse:
    """Plan a trip from structured parameters.

    Defined `def`, not `async def`: planning runs the whole agent graph
    (several blocking LLM calls), so FastAPI runs it in a worker thread
    instead of stalling the event loop.
    """
    return _run(lambda: plan_trip(payload))


@router.post("/plan-from-prompt", response_model=PlanTripResponse)
def create_plan_from_prompt(payload: PlanFromPromptRequest) -> PlanTripResponse:
    """Plan a trip from one free-text sentence — parses it into the same
    structured parameters `create_plan` takes, then runs the same pipeline."""
    try:
        return _run(
            lambda: plan_trip_from_prompt(
                payload.prompt,
                include_flights=payload.include_flights,
                include_hotels=payload.include_hotels,
                start_date=payload.start_date,
                end_date=payload.end_date,
            )
        )
    except PromptParseError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"Couldn't understand that trip request: {exc}"
        ) from exc


@router.post("/{thread_id}/revise", response_model=PlanTripResponse)
def revise_plan(
    thread_id: str, payload: ReviseTripRequest, traveller_id: TravellerId = None
) -> PlanTripResponse:
    """Apply one change to an already-planned trip.

    Builds on the newest version of `thread_id` and saves the result as the
    next version — the earlier ones stay exactly as they were, so the whole
    history is still there afterwards.

    With a traveller id, what the change says about the traveller ("no
    early flights, ever") is then remembered for their next trips, in the
    background (app/agent/long_term_memory.py).
    """
    previous = get_store().get_latest(thread_id)
    if previous is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No trip {thread_id}")

    response = _run(lambda: revise_trip(previous, payload.change_request), kind="revision")
    remember_in_background(traveller_id, payload.change_request, response.trip)
    return response


@router.get("/{thread_id}/history", response_model=TripHistoryResponse)
def get_history(thread_id: str) -> TripHistoryResponse:
    """Every version of one trip, oldest first — version 1 is the original."""
    versions = get_store().list_versions(thread_id)
    if not versions:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No trip {thread_id}")

    return TripHistoryResponse(thread_id=thread_id, versions=versions)


@router.get("", response_model=TripListResponse)
def list_trips() -> TripListResponse:
    return TripListResponse(trips=get_store().list_all())


@router.get("/{trip_id}", response_model=PlannedTrip)
def get_trip(trip_id: str) -> PlannedTrip:
    trip = get_store().get(trip_id)
    if trip is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No trip {trip_id}")
    return trip
