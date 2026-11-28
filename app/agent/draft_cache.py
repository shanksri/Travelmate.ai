"""A semantic cache for the itinerary agent: reuse the days written for an
earlier request that means the same, instead of writing them again.

The itinerary step is a plan's slowest and costliest call (one long answer,
15-25 s). It runs after the route, flights and hotels are known, so this
cache is consulted there, inside the itinerary step (app/agent/nodes.py),
not when the request arrives.

"Means the same" has two halves:

- **Exactly the same** (`key`): everything that shapes the days and that
  similarity can't be trusted with. "5 days in Kerala" and "6 days in
  Kerala" embed almost identically, but they're different plans.
    - the route: each town and its nights, in order (and so the length);
    - the month: Kerala in July is monsoon, in December it isn't;
    - the pace, the number of travellers (costs are for the whole party)
      and the budget band;
    - when the outbound flight lands and the return leaves, by part of the
      day, since day 1 starts when the flight lands;
    - what long-term memory recalled, so a vegetarian's plan is only
      reused for the same facts.
- **Similar in meaning** (`soft_text`, embedded): the interests. "food,
  history" and "local cuisine, old forts" can share a draft.

A saved draft is reused when it's at least `draft_cache_min_similarity`
similar and younger than `draft_cache_days`, and doesn't name a hotel,
airline or departure time booked for its own trip but not this one (day 1
may say "after your IndiGo flight lands"). Its days are moved onto the new
trip's dates; the towns are the same, since the route is part of the key.
Flights and hotels aren't part of a draft; they're searched fresh every
time.

Never cached, either way: a request with free-text notes. Notes can be
personal ("for my mother's 60th"), and a draft written around them must
not turn up in someone else's plan.

Every lookup logs what it found and the scores, to tune the threshold from.
To see the drafts: `docker compose exec db psql -U travelmate -c "SELECT id,
key, soft_text, hits FROM itinerary_drafts"`.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

import openai
from pydantic import ValidationError

from app.agent.budget import budget_level
from app.core.config import get_settings
from app.draft_store import CachedDraft, DraftStore, get_draft_store
from app.embeddings import Embedder, OpenAIEmbedder
from app.models.itinerary import DraftItinerary, FlightLeg, HotelStay, TripRequest

logger = logging.getLogger(__name__)

# How many drafts sharing a key are considered, most similar first.
MAX_CANDIDATES = 3


@dataclass
class DraftLookup:
    """One trip, as the cache compares it."""

    key: str
    soft_text: str
    booking_words: list[str]
    # Set by `find`, so `save` needn't embed the same text again.
    embedding: list[float] | None = None


@dataclass(frozen=True)
class CacheHit:
    draft: DraftItinerary
    entry_id: int
    similarity: float


def _part_of_day(moment: datetime | None) -> str:
    if moment is None:
        return "time unknown"  # sample flights have no times
    hour = moment.hour
    if hour < 5:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    if hour < 21:
        return "evening"
    return "night"


def _lands(leg: FlightLeg) -> datetime | None:
    """Departure plus duration. Ignores time zones, as the itinerary prompt
    does: it's given the departure time and the length."""
    if leg.departure_at is None:
        return None
    return leg.departure_at + timedelta(hours=leg.duration_hours or 0)


def draft_key(
    request: TripRequest,
    stays: list[HotelStay],
    outbound: FlightLeg | None,
    return_flight: FlightLeg | None,
) -> str:
    """The parts that must match exactly, as JSON text."""
    return json.dumps(
        {
            "route": [f"{stay.city.strip().lower()}:{stay.nights}" for stay in stays],
            "month": request.start_date.month,
            "pace": request.pace,
            "travellers": request.travelers,
            "budget": budget_level(request) if request.budget is not None else "none",
            "lands": _part_of_day(_lands(outbound)) if outbound else "no flight",
            "leaves": (
                _part_of_day(return_flight.departure_at) if return_flight else "no flight"
            ),
            "remembered": sorted(request.remembered),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def soft_text(request: TripRequest) -> str:
    """The parts compared by meaning."""
    interests = ", ".join(sorted(i.strip().lower() for i in request.interests if i.strip()))
    return f"Interests: {interests or 'none in particular'}"


def booking_words(
    stays: list[HotelStay], outbound: FlightLeg | None, return_flight: FlightLeg | None
) -> list[str]:
    """What was booked that a draft may name: hotels, airlines, times."""
    words = {stay.booked.name for stay in stays if stay.booked}
    for leg in (outbound, return_flight):
        if leg is not None:
            words.add(leg.carrier)
            if leg.departure_at is not None:
                words.add(leg.departure_at.strftime("%H:%M"))
    return sorted(word.strip() for word in words if word and word.strip())


def _written_text(draft: dict) -> str:
    """Everything in a draft written as prose (not the `time` fields)."""
    parts = list(draft.get("notes") or [])
    for day in draft.get("days") or []:
        parts.append(day.get("summary") or "")
        for activity in day.get("activities") or []:
            parts += [activity.get(k) or "" for k in ("title", "description", "location")]
    return "\n".join(parts).lower()


def _redated(saved: dict, request: TripRequest) -> DraftItinerary:
    """A saved draft moved onto this trip's dates, otherwise exactly as
    written."""
    draft = DraftItinerary.model_validate(saved)
    dates = request.dates
    if len(draft.days) != len(dates):
        raise ValueError(f"{len(draft.days)} days saved for a {len(dates)}-day trip")
    days = [
        day.model_copy(update={"day": n, "date": d})
        for n, (day, d) in enumerate(zip(draft.days, dates, strict=True), start=1)
    ]
    return DraftItinerary(days=days, notes=draft.notes)


class DraftCache:
    def __init__(
        self,
        store: DraftStore,
        embedder: Embedder,
        min_similarity: float,
        max_age_days: int,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._min_similarity = min_similarity
        self._max_age_days = max_age_days

    def lookup_for(
        self,
        request: TripRequest,
        stays: list[HotelStay],
        outbound: FlightLeg | None,
        return_flight: FlightLeg | None,
    ) -> DraftLookup | None:
        """How the cache sees this trip. None when it mustn't use the cache:
        turned off, or a request with notes."""
        if self._max_age_days <= 0:
            return None
        if request.notes:
            logger.info("draft cache: not used, the request has notes")
            return None
        return DraftLookup(
            key=draft_key(request, stays, outbound, return_flight),
            soft_text=soft_text(request),
            booking_words=booking_words(stays, outbound, return_flight),
        )

    def find(self, lookup: DraftLookup, request: TripRequest) -> CacheHit | None:
        """A saved draft for this trip, re-dated, or None. Never raises: a
        failure costs the cache, not the plan."""
        try:
            [lookup.embedding] = self._embedder.embed([lookup.soft_text])
            candidates = self._store.search(
                lookup.key, lookup.embedding, max_age_days=self._max_age_days,
                limit=MAX_CANDIDATES,
            )
        except Exception:
            logger.warning("draft cache: lookup failed; writing the days", exc_info=True)
            return None
        if not candidates:
            logger.info("draft cache: miss, nothing saved with key %s", lookup.key)
            return None

        for candidate in candidates:
            if candidate.similarity < self._min_similarity:
                logger.info(
                    "draft cache: miss, entry %d is %.3f similar (needs %.2f): %r",
                    candidate.id, candidate.similarity, self._min_similarity, lookup.soft_text,
                )
                break  # the rest are less similar still
            stale = self._stale_bookings(candidate, lookup)
            if stale:
                logger.info(
                    "draft cache: entry %d (%.3f) names %s, booked for its own trip but "
                    "not this one", candidate.id, candidate.similarity, stale,
                )
                continue
            try:
                draft = _redated(candidate.draft, request)
            except (ValidationError, ValueError) as exc:
                logger.warning("draft cache: entry %d unusable: %s", candidate.id, exc)
                continue
            try:
                self._store.hit(candidate.id)
            except Exception:
                logger.warning("draft cache: couldn't count a hit", exc_info=True)
            logger.info("draft cache: hit, entry %d (%.3f)", candidate.id, candidate.similarity)
            return CacheHit(draft, candidate.id, candidate.similarity)
        return None

    @staticmethod
    def _stale_bookings(candidate: CachedDraft, lookup: DraftLookup) -> list[str]:
        written = _written_text(candidate.draft)
        return [
            word for word in candidate.booking_words
            if word not in lookup.booking_words and word.lower() in written
        ]

    def save(self, lookup: DraftLookup, draft: DraftItinerary) -> None:
        """Keep a freshly written draft for next time. Never raises."""
        try:
            embedding = lookup.embedding or self._embedder.embed([lookup.soft_text])[0]
            entry_id = self._store.add(
                lookup.key, lookup.soft_text, embedding, draft.model_dump(mode="json"),
                lookup.booking_words,
            )
            logger.info("draft cache: saved entry %d", entry_id)
        except Exception:
            logger.warning("draft cache: couldn't save the draft", exc_info=True)


@lru_cache
def get_draft_cache() -> DraftCache:
    settings = get_settings()
    return DraftCache(
        get_draft_store(),
        OpenAIEmbedder(openai.OpenAI(), settings.embedding_model),
        settings.draft_cache_min_similarity,
        settings.draft_cache_days,
    )
