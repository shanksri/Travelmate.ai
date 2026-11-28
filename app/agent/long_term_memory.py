"""Long-term memory: facts about a traveller that carry from one trip to the next.

Short-term memory (app/agent/memory.py) is one trip's edit history. This is
about the traveller: "vegetarian", "dislikes early flights", "loved the
houseboat in Alleppey". It belongs to an anonymous id the page keeps in the
browser (no login) and sends as the `X-Traveller-Id` header. Requests
without one (the CLI, `POST /trips/plan`) neither recall nor remember.

Remembering, after a trip is saved or changed (`remember`), on a thread of
its own, so it never slows down or breaks a plan:

  1. The traveller's words are embedded, and the facts they bear on are
     looked up: the same lookup as recalling, below.
  2. One LLM call reads the words beside those facts. It returns new facts
     worth keeping, and the ids of facts the words contradict ("I eat fish
     now" against "vegetarian").
  3. Contradicted facts are deleted. Each new fact is embedded and
     compared with the nearest fact already stored: at
     `DUPLICATE_SIMILARITY` or above it's the same fact again, so the old
     one is counted instead of a second copy added.

Recalling, before a trip is planned (`recall`, the ask graph's `recall`
step), returns two kinds of fact:

  - Every `preference` (diet, pace, flights, hotels...), the most recently
    seen first. They apply to any trip, and a similarity search would miss
    them: "5 days in Kerala" isn't close in meaning to "vegetarian", though
    it's exactly the fact that trip needs.
  - The `place` facts at least `memory_min_similarity` similar to the
    request. This is the semantic search: a Kerala request recalls the
    Alleppey houseboat, not the temples in Kyoto.

What's recalled goes on the request (`TripRequest.remembered`), so every
prompt that describes the request includes it, and the saved trip shows
what memory contributed.

The facts live in Postgres with pgvector (app/memory_store.py). To see
them: `docker compose exec db psql -U travelmate -c "SELECT id, kind, text,
times_seen FROM traveller_memories"`.
"""

import json
import logging
import threading
from functools import lru_cache
from typing import Literal, Protocol

import openai
from pydantic import BaseModel

from app.agent.llm import LLM, OpenAILLM
from app.agent.prompts import MEMORY_SYSTEM
from app.core.config import get_settings
from app.memory_store import EMBEDDING_DIMENSIONS, Memory, MemoryStore, get_memory_store
from app.models.itinerary import PlannedTrip

logger = logging.getLogger(__name__)

# A new fact at least this similar to one already stored is the same fact
# said again ("Vegetarian" and "Vegetarian; no meat").
DUPLICATE_SIMILARITY = 0.9
# The most of each kind put into one prompt.
MAX_PREFERENCES = 12
MAX_PLACES = 5
# How much of the traveller's words is kept beside each fact.
MAX_SOURCE_CHARS = 1000


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...


class OpenAIEmbedder:
    def __init__(self, client: openai.OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model, input=texts, dimensions=EMBEDDING_DIMENSIONS
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class MemoryNote(BaseModel):
    kind: Literal["preference", "place"]
    text: str


class MemoryUpdate(BaseModel):
    """What the LLM makes of the traveller's words (MEMORY_SYSTEM)."""

    remember: list[MemoryNote]
    forget: list[int]


class LongTermMemory:
    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        llm: LLM,
        min_similarity: float,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._min_similarity = min_similarity

    def recall(self, traveller_id: str, words: str) -> list[Memory]:
        """What's known about this traveller that bears on `words` (their
        request): every preference, and the places similar enough to it."""
        [query] = self._embedder.embed([words])
        return self._relevant(traveller_id, query)

    def _relevant(self, traveller_id: str, query: list[float]) -> list[Memory]:
        preferences = self._store.recent(traveller_id, kind="preference", limit=MAX_PREFERENCES)
        places = []
        for memory in self._store.search(traveller_id, query, kind="place", limit=MAX_PLACES):
            kept = memory.similarity >= self._min_similarity
            # Every score, kept or not: what the cut-off is tuned from.
            logger.info(
                "memory: place %.3f %s (cut-off %.2f): %s",
                memory.similarity,
                "recalled" if kept else "not recalled",
                self._min_similarity,
                memory.text,
            )
            if kept:
                places.append(memory)
        return preferences + places

    def remember(self, traveller_id: str, words: str, trip: PlannedTrip) -> MemoryUpdate:
        """Keep what `words` (a trip request, or a change to `trip`) say about
        the traveller that should shape their future trips."""
        [query] = self._embedder.embed([words])
        known = self._relevant(traveller_id, query)
        answer = self._llm.complete(
            system=MEMORY_SYSTEM, user=_memory_prompt(words, trip, known), schema=MemoryUpdate
        )
        update = MemoryUpdate.model_validate_json(answer)

        # Only facts the model was shown: an id it made up, or one belonging
        # to someone else, is never deleted.
        shown = {memory.id for memory in known}
        forget = [memory_id for memory_id in update.forget if memory_id in shown]
        if forget:
            self._store.forget(traveller_id, forget)
            logger.info("memory: forgot %s", forget)

        notes = [note for note in update.remember if note.text.strip()]
        if not notes:
            return update
        embeddings = self._embedder.embed([note.text.strip() for note in notes])
        for note, embedding in zip(notes, embeddings, strict=True):
            nearest = self._store.search(traveller_id, embedding, limit=1)
            if nearest and nearest[0].similarity >= DUPLICATE_SIMILARITY:
                self._store.seen_again(traveller_id, nearest[0].id)
                logger.info(
                    "memory: %r is %r again (%.3f)", note.text, nearest[0].text,
                    nearest[0].similarity,
                )
                continue
            self._store.add(
                traveller_id, note.kind, note.text.strip(), embedding, words[:MAX_SOURCE_CHARS]
            )
            logger.info("memory: remembered (%s) %r", note.kind, note.text)
        return update


def _memory_prompt(words: str, trip: PlannedTrip, known: list[Memory]) -> str:
    said = "a change to the planned trip" if trip.version > 1 else "a new trip request"
    lines = [
        f"Trip: {trip.itinerary.destination}, {trip.request.start_date.isoformat()} to "
        f"{trip.request.end_date.isoformat()}",
        f"The traveller's words ({said}): {json.dumps(words, ensure_ascii=False)}",
        "",
        "Already remembered:",
    ]
    lines += [f"[{memory.id}] ({memory.kind}) {memory.text}" for memory in known] or [
        "(nothing yet)"
    ]
    return "\n".join(lines)


def remember_in_background(
    traveller_id: str | None,
    words: str,
    trip: PlannedTrip,
    memory: LongTermMemory | None = None,
) -> threading.Thread | None:
    """`memory.remember(...)` on a thread of its own, after the trip is
    saved. A failure is logged and goes no further: the trip is already
    saved and shown. Returns the thread (tests wait for it), or None when
    there's no traveller id."""
    if not traveller_id:
        return None

    def run() -> None:
        try:
            (memory or get_long_term_memory()).remember(traveller_id, words, trip)
        except Exception:
            logger.exception("memory: couldn't remember anything from trip %s", trip.id)

    thread = threading.Thread(target=run, name=f"remember-{trip.id}", daemon=True)
    thread.start()
    return thread


@lru_cache
def get_long_term_memory() -> LongTermMemory:
    settings = get_settings()
    client = openai.OpenAI()
    return LongTermMemory(
        get_memory_store(),
        OpenAIEmbedder(client, settings.embedding_model),
        OpenAILLM(client, settings.model, settings.temperature, settings.max_tokens),
        settings.memory_min_similarity,
    )
