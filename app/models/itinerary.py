"""Domain models for a planned trip.

`Itinerary` is the contract between the agent and everything else: the agent
must produce one that validates, and the API returns exactly this shape.

Money fields are deliberately currency-neutral (`total`, `nightly`, `budget`,
`estimated_cost`) rather than named after a currency. What they're
denominated in is `Itinerary.currency`, which is INR everywhere now. Trips
stored before that switch carry `currency: "USD"` and their old `*_usd`
field names, so each model below maps those old names onto the new ones —
the amounts are left exactly as they were, because an old trip really was
priced in dollars and relabelling it rupees would be a lie.
"""

from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, create_model, model_validator

ActivityCategory = Literal[
    "food", "sightseeing", "transit", "lodging", "activity", "rest"
]
Pace = Literal["relaxed", "balanced", "packed"]

DEFAULT_CURRENCY = "INR"

# The longest trip accepted, counted in nights (end_date - start_date).
MAX_TRIP_NIGHTS = 60


def _rename_legacy_usd_fields(data: object, renames: dict[str, str]) -> object:
    """Map pre-INR `*_usd` keys onto their currency-neutral replacements.

    Only fills a new key that isn't already present, so a current payload is
    untouched and a legacy one loads without its amounts being reinterpreted.
    """
    if not isinstance(data, dict):
        return data

    patched = dict(data)
    for old, new in renames.items():
        if old in patched and new not in patched:
            patched[new] = patched.pop(old)
    return patched


class TripRequest(BaseModel):
    """What the traveller asks for."""

    start_date: date
    end_date: date
    travelers: int = Field(default=1, ge=1, le=20)
    destination: str | None = Field(
        default=None, description="Leave unset to let the agent suggest one."
    )
    origin: str | None = None
    budget: float | None = Field(default=None, gt=0, description="Total for the party.")
    interests: list[str] = Field(default_factory=list)
    pace: Pace = "balanced"
    notes: str | None = None
    # Whether to search for flights / lodging at all. Default on, so every
    # entry point that doesn't ask (the CLI, POST /trips/plan, trips stored
    # before these existed) behaves as it always has; the frontend sends both
    # explicitly from its checkboxes.
    include_flights: bool = True
    include_hotels: bool = True
    # What kind of places to look up on Google Maps for each city of the trip
    # ("restaurants"), when the traveller asked for that alongside the plan.
    places_per_city: str | None = None
    # What the input guardrail thinks the traveller should know before going
    # (a permit, the season, an advisory), one sentence each. The trip is
    # still planned; these are shown with it and given to the itinerary agent.
    cautions: list[str] = Field(default_factory=list)
    # What long-term memory recalled about the traveller before planning
    # ("Vegetarian; eats no meat or fish"), one fact each. Every prompt that
    # describes the request includes them; kept with the trip, so it shows
    # what memory contributed (app/agent/long_term_memory.py).
    remembered: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_usd_names(cls, data: object) -> object:
        return _rename_legacy_usd_fields(data, {"budget_usd": "budget"})

    @model_validator(mode="after")
    def _dates_are_ordered(self) -> "TripRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must not be before start_date")
        if (self.end_date - self.start_date).days > MAX_TRIP_NIGHTS:
            raise ValueError("trips longer than 60 days are not supported")
        return self

    @property
    def nights(self) -> int:
        return (self.end_date - self.start_date).days

    @property
    def dates(self) -> list[date]:
        """One entry per calendar day of the trip, start to end inclusive —
        the single source of truth for "which dates need a `days` entry",
        shared by the itinerary prompt and its own response validation so
        neither has to re-derive it (and risk disagreeing) from arithmetic."""
        return [self.start_date + timedelta(days=offset) for offset in range(self.nights + 1)]


class Activity(BaseModel):
    time: str = Field(description="Local start time, 24h 'HH:MM'.")
    title: str
    description: str = ""
    location: str | None = None
    category: ActivityCategory = "activity"
    estimated_cost: float | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_usd_names(cls, data: object) -> object:
        return _rename_legacy_usd_fields(data, {"estimated_cost_usd": "estimated_cost"})


class DayPlan(BaseModel):
    day: int = Field(ge=1, description="1-indexed day of the trip.")
    date: date
    summary: str
    # The one city the day is based in. Used to look up places per city
    # (app/agent/assistant.py); optional, since trips planned before it
    # existed don't have it.
    city: str | None = None
    activities: list[Activity] = Field(default_factory=list)


class FlightLeg(BaseModel):
    """One flight leg, built from a real search result — never LLM-authored,
    so the carrier, price and timing here can't be hallucinated."""

    carrier: str
    origin: str
    destination: str
    depart_date: date
    departure_at: datetime | None = Field(
        default=None,
        description="Local departure time, when the source knows it. Mock data doesn't.",
    )
    stops: int = 0
    duration_hours: float | None = None
    price_per_person: float | None = Field(default=None, ge=0)
    total: float | None = Field(default=None, ge=0)
    rationale: str | None = Field(
        default=None, description="The flight agent's reasoning for this pick."
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_usd_names(cls, data: object) -> object:
        return _rename_legacy_usd_fields(
            data, {"price_usd_per_person": "price_per_person", "total_usd": "total"}
        )


class LodgingOption(BaseModel):
    """One candidate place to stay, built from a real search result."""

    name: str
    tier: str | None = None
    rating: float | None = None
    neighbourhood: str | None = None
    nightly: float | None = Field(default=None, ge=0)
    total: float | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_usd_names(cls, data: object) -> object:
        return _rename_legacy_usd_fields(data, {"nightly_usd": "nightly", "total_usd": "total"})


class DraftItinerary(BaseModel):
    """What the itinerary agent itself is asked to produce — just the days.

    Flights and lodging are assembled separately from real search results
    (see app/agent/nodes.py) and merged in to make the full `Itinerary`; the
    agent never re-types facts it could get wrong.
    """

    days: list[DayPlan]
    notes: list[str] = Field(default_factory=list)


@lru_cache
def draft_itinerary_for(day_count: int) -> type[DraftItinerary]:
    """`DraftItinerary` requiring exactly `day_count` days.

    Sent as the structured-output schema, `minItems` = `maxItems` = the
    trip's length stops the model ending the list early. Seen live with the
    plain schema: gpt-4o-mini returned a single day for a 4-day trip in 1-3
    answers out of 4, which the retry loop hid at the cost of extra calls,
    and once failed a plan outright after three tries. With the exact length,
    6 of 6 came back complete.
    """
    return create_model(
        "DraftItinerary",
        __base__=DraftItinerary,
        days=(list[DayPlan], Field(min_length=day_count, max_length=day_count)),
    )


SourceStatus = Literal["live", "cached", "stale", "unavailable", "sample"]


class DataSource(BaseModel):
    """Where one set of results came from, so the page can say so.

    - live: searched just now.
    - cached: a search from earlier, still fresh (under 6 h by default).
    - stale: the live search failed; an older search, labelled with its age.
    - unavailable: nothing to show; `detail` says why, `link` lets the
      traveller search for themselves.
    - sample: deterministic sample data (TRAVELMATE_PROVIDER=mock), never
      real prices. Labelled because it was mistaken for real data twice.
    """

    status: SourceStatus
    provider: str
    fetched_at: datetime | None = None
    detail: str | None = None
    link: str | None = None


class RouteStop(BaseModel):
    """One town the trip sleeps in, for a run of nights."""

    city: str = Field(
        description="The town's common official name, e.g. 'Thiruvananthapuram', not 'Trivandrum'."
    )
    area: str = Field(description="Its state or region and country, e.g. 'Kerala, India'.")
    nights: int = Field(ge=0)


class RoutePlan(BaseModel):
    """Where the trip sleeps and which airports it uses, decided before any
    search: flights go to `fly_into` and leave from `fly_out_of`, and each
    stop gets its own hotel search for its own dates."""

    stops: list[RouteStop]
    fly_into: str | None = Field(
        description="The city whose airport the traveller arrives at; null if no flights."
    )
    fly_out_of: str | None = Field(
        description="The city whose airport the traveller leaves from; null if no flights."
    )
    reasoning: str


class HotelStay(BaseModel):
    """The nights spent in one town: where, when, and the hotels found there.
    The first option is the booked one."""

    city: str
    check_in: date
    nights: int = Field(ge=0)
    options: list[LodgingOption] = Field(default_factory=list)
    # Where `options` came from; None when hotels weren't searched.
    source: DataSource | None = None

    @property
    def check_out(self) -> date:
        return self.check_in + timedelta(days=self.nights)

    @property
    def booked(self) -> LodgingOption | None:
        return self.options[0] if self.options else None


class BudgetCheck(BaseModel):
    """The plan's cost against the traveller's budget, worked out in code
    (app/agent/budget.py), never by a model."""

    budget: float
    total: float
    flights: float
    hotels: float
    activities: float
    within: bool
    # Parts with no price in the total: not requested, or none found.
    missing: list[str] = Field(default_factory=list)
    message: str


class Itinerary(BaseModel):
    destination: str
    start_date: date
    end_date: date
    travelers: int
    outbound_flight: FlightLeg | None = None
    return_flight: FlightLeg | None = None
    # Every option the search returned for each leg, cheapest first — what the
    # cheapest-vs-fastest comparison is built from. `outbound_flight` /
    # `return_flight` above remain the one actually selected and costed.
    outbound_options: list[FlightLeg] = Field(default_factory=list)
    return_options: list[FlightLeg] = Field(default_factory=list)
    # Where each of the above came from. None when that part wasn't searched
    # (its box unticked, no origin) and on trips planned before these existed.
    outbound_source: DataSource | None = None
    return_source: DataSource | None = None
    # The route, one entry per town slept in, in order, each with its own
    # hotels. Empty on trips planned before routes existed and had no hotel.
    stays: list[HotelStay] = Field(default_factory=list)
    days: list[DayPlan]
    currency: str = DEFAULT_CURRENCY
    total_estimated_cost: float | None = Field(default=None, ge=0)
    notes: list[str] = Field(default_factory=list)
    # Set when the traveller gave a budget.
    budget_check: BudgetCheck | None = None

    @model_validator(mode="before")
    @classmethod
    def _legacy_hotel_list_is_one_stay(cls, data: object) -> object:
        """Trips planned before routes had one hotel list for the whole trip
        (`lodging_options`, `lodging_source`). That's one stay at the
        destination for every night, which is how it was searched."""
        if not isinstance(data, dict) or "stays" in data:
            return data
        data = dict(data)
        options = data.pop("lodging_options", None) or []
        source = data.pop("lodging_source", None)
        if options or source:
            start = date.fromisoformat(str(data["start_date"]))
            end = date.fromisoformat(str(data["end_date"]))
            data["stays"] = [
                {
                    "city": data.get("destination", ""),
                    "check_in": start,
                    "nights": (end - start).days,
                    "options": options,
                    "source": source,
                }
            ]
        return data

    @property
    def hotel_cost(self) -> float:
        return sum((stay.booked.total or 0) for stay in self.stays if stay.booked)


class PlannedTrip(BaseModel):
    """One version of an itinerary, plus how the agent pipeline arrived at it.

    `id` identifies this version; `thread_id` groups every version of the same
    trip together and is what survives a revision. Planning a new trip starts
    a new thread at version 1; each accepted change appends version 2, 3, ...
    under the same thread, so the store keeps the whole history rather than
    overwriting (see app/store.py).
    """

    id: str
    thread_id: str
    version: int = Field(default=1, ge=1)
    change_note: str | None = Field(
        default=None,
        description="What was asked for to produce this version. None on the original.",
    )
    request: TripRequest
    itinerary: Itinerary
    agent_trace: list[str] = Field(default_factory=list)
    summary: str = ""

    @model_validator(mode="before")
    @classmethod
    def _legacy_rows_are_version_one_of_their_own_thread(cls, data: object) -> object:
        """Trips stored before versioning existed have no `thread_id`. Treating
        each one as version 1 of a thread named after its own id is exactly
        right — they have no history — and means old rows still load."""
        if isinstance(data, dict) and "thread_id" not in data and "id" in data:
            return {**data, "thread_id": data["id"]}
        return data
