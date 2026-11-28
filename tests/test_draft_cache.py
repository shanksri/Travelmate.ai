"""The itinerary draft cache: which requests may share a draft, and how a
reused draft is fitted to the new trip. Embeddings are the bag-of-words
FakeEmbedder (similar = words in common)."""

import json
import logging
from datetime import date, datetime, timedelta

import pytest
from conftest import FakeEmbedder

from app.agent.draft_cache import DraftCache, draft_key
from app.draft_store import InMemoryDraftStore
from app.models.itinerary import (
    Activity,
    DayPlan,
    DraftItinerary,
    FlightLeg,
    HotelStay,
    LodgingOption,
    TripRequest,
)

START = date(2027, 1, 10)


def trip(start=START, nights=2, **fields) -> TripRequest:
    defaults = dict(destination="Kerala", travelers=2, interests=["food", "history"])
    return TripRequest(start_date=start, end_date=start + timedelta(days=nights),
                       **(defaults | fields))


def stays_for(request, *route, hotel="Casa Vista Resort"):
    """(town, nights) pairs from the trip's start, each with one hotel."""
    stays, day = [], request.start_date
    for city, nights in route or (("Kochi", request.nights),):
        options = [LodgingOption(name=hotel, total=9000)] if hotel else []
        stays.append(HotelStay(city=city, check_in=day, nights=nights, options=options))
        day += timedelta(days=nights)
    return stays


def bases(request, stays):
    by_date = {}
    for stay in stays:
        for n in range(stay.nights):
            by_date[(stay.check_in + timedelta(days=n)).isoformat()] = stay.city
    return {d.isoformat(): by_date.get(d.isoformat(), stays[-1].city) for d in request.dates}


def draft_for(request, stays, mention=""):
    towns = bases(request, stays)
    return DraftItinerary(
        days=[
            DayPlan(
                day=n,
                date=d,
                summary=f"Day {n} in {towns[d.isoformat()]}",
                city=towns[d.isoformat()],
                activities=[Activity(time="09:00", title="Fort Kochi walk",
                                     description=f"Old Dutch streets. {mention}".strip())],
            )
            for n, d in enumerate(request.dates, start=1)
        ],
        notes=["Carry an umbrella."],
    )


def flight(hour, carrier="IndiGo", hours=3.0):
    return FlightLeg(carrier=carrier, origin="DEL", destination="COK", depart_date=START,
                     departure_at=datetime(2027, 1, 10, hour, 15), duration_hours=hours)


@pytest.fixture
def store():
    return InMemoryDraftStore()


@pytest.fixture
def cache(store):
    return DraftCache(store, FakeEmbedder(), min_similarity=0.9, max_age_days=30)


def saved(cache, request, stays, outbound=None, return_flight=None, mention=""):
    lookup = cache.lookup_for(request, stays, outbound, return_flight)
    cache.save(lookup, draft_for(request, stays, mention))
    return lookup


def find(cache, request, stays, outbound=None, return_flight=None):
    lookup = cache.lookup_for(request, stays, outbound, return_flight)
    return cache.find(lookup, request)


# --- reuse -----------------------------------------------------------------------


def test_a_draft_is_reused_for_the_same_trip_on_other_dates(cache, store):
    first = trip()
    saved(cache, first, stays_for(first))
    later = trip(start=START + timedelta(days=9))  # same month

    hit = find(cache, later, stays_for(later))

    assert hit is not None and hit.similarity == pytest.approx(1.0)
    assert [d.date for d in hit.draft.days] == later.dates
    assert [d.day for d in hit.draft.days] == [1, 2, 3]
    assert hit.draft.days[0].activities[0].title == "Fort Kochi walk"
    assert hit.draft.notes == ["Carry an umbrella."]
    assert store._rows[hit.entry_id].hits == 1


def test_interests_are_compared_by_meaning(cache):
    first = trip(interests=["food", "history"])
    saved(cache, first, stays_for(first))

    same = trip(interests=["History", "food"])
    different = trip(interests=["beaches", "nightlife"])

    assert find(cache, same, stays_for(same)) is not None
    assert find(cache, different, stays_for(different)) is None


@pytest.mark.parametrize(
    "change",
    [
        {"nights": 3},  # one day longer
        {"start": date(2027, 7, 10)},  # another month: monsoon
        {"pace": "packed"},
        {"travelers": 4},
        {"budget": 60_000},  # 10,000 a head a day: "low"
        {"remembered": ["Vegetarian; eats no meat or fish"]},
    ],
)
def test_anything_outside_the_interests_must_match_exactly(cache, change):
    first = trip()
    saved(cache, first, stays_for(first))

    other = trip(**change)

    assert find(cache, other, stays_for(other)) is None


def test_another_route_of_the_same_length_is_another_plan(cache):
    first = trip()
    saved(cache, first, stays_for(first, ("Kochi", 1), ("Munnar", 1)))

    other = trip()

    assert find(cache, other, stays_for(other, ("Kochi", 1), ("Alleppey", 1))) is None
    hit = find(cache, other, stays_for(other, ("Kochi", 1), ("Munnar", 1)))
    assert [d.city for d in hit.draft.days] == ["Kochi", "Munnar", "Munnar"]


def test_flights_count_by_when_they_land_and_leave(cache):
    first = trip()
    saved(cache, first, stays_for(first), outbound=flight(7), return_flight=flight(18))

    assert find(cache, first, stays_for(first), flight(8), flight(19)) is not None  # same parts
    assert find(cache, first, stays_for(first), flight(13), flight(18)) is None  # lands later
    assert find(cache, first, stays_for(first)) is None  # no flights at all


def test_a_draft_naming_a_hotel_this_trip_did_not_book_is_not_reused(cache, caplog):
    first = trip()
    saved(cache, first, stays_for(first), mention="Check in at Casa Vista Resort first.")
    other = trip()

    with caplog.at_level(logging.INFO, logger="app.agent.draft_cache"):
        missed = find(cache, other, stays_for(other, hotel="Hotel Ocean View"))

    assert missed is None
    assert "names ['Casa Vista Resort'], booked for its own trip" in caplog.text
    # Booked again: the mention is right, so the draft can be reused.
    assert find(cache, other, stays_for(other)) is not None


def test_a_draft_that_names_no_booking_is_reused_whatever_was_booked(cache):
    first = trip()
    saved(cache, first, stays_for(first), outbound=flight(7, carrier="IndiGo"))

    other = trip()

    assert find(cache, other, stays_for(other, hotel="Hotel Ocean View"),
                outbound=flight(8, carrier="Air India")) is not None


def test_drafts_expire(cache, store):
    first = trip()
    saved(cache, first, stays_for(first))
    for row in store._rows.values():
        row.created_at -= 31 * 86400

    assert find(cache, first, stays_for(first)) is None


# --- never used ----------------------------------------------------------------


def test_a_request_with_notes_never_uses_the_cache(cache):
    request = trip(notes="For my mother's 60th birthday")

    assert cache.lookup_for(request, stays_for(request), None, None) is None


def test_zero_days_turns_the_cache_off(store):
    off = DraftCache(store, FakeEmbedder(), min_similarity=0.9, max_age_days=0)
    request = trip()

    assert off.lookup_for(request, stays_for(request), None, None) is None


def test_a_failing_cache_costs_the_cache_not_the_plan(store, caplog):
    class BrokenEmbedder:
        def embed(self, texts):
            raise RuntimeError("no credits")

    broken = DraftCache(store, BrokenEmbedder(), min_similarity=0.9, max_age_days=30)
    request = trip()
    lookup = broken.lookup_for(request, stays_for(request), None, None)

    with caplog.at_level(logging.WARNING, logger="app.agent.draft_cache"):
        assert broken.find(lookup, request) is None
        broken.save(lookup, draft_for(request, stays_for(request)))

    assert "lookup failed" in caplog.text and "couldn't save" in caplog.text
    assert store._rows == {}


# --- the key ---------------------------------------------------------------------


def test_the_key_is_readable_json():
    request = trip(budget=300_000)

    key = json.loads(draft_key(request, stays_for(request, ("Kochi", 1), ("Munnar", 1)),
                               flight(7), flight(18)))

    assert key == {
        "route": ["kochi:1", "munnar:1"],
        "month": 1,
        "pace": "balanced",
        "travellers": 2,
        "budget": "high",
        "lands": "morning",
        "leaves": "evening",
        "remembered": [],
    }
