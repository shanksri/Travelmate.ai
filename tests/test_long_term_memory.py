"""Long-term memory: what's remembered about a traveller from their words, and
what's recalled for their next trip. Embeddings are the bag-of-words
FakeEmbedder (similar = words in common); the LLM is scripted."""

import json
import logging

import pytest
from conftest import FakeEmbedder, FakeLLM, sample_planned_trip

from app.agent.long_term_memory import (
    LongTermMemory,
    MemoryUpdate,
    remember_in_background,
)
from app.agent.prompts import MEMORY_SYSTEM, describe_request
from app.embeddings import cosine_similarity, vector_literal
from app.memory_store import InMemoryMemoryStore

ME = "browser-me-1"
SOMEONE_ELSE = "browser-other-2"


def answer(remember=(), forget=()) -> str:
    return json.dumps(
        {"remember": [{"kind": k, "text": t} for k, t in remember], "forget": list(forget)}
    )


@pytest.fixture
def store() -> InMemoryMemoryStore:
    return InMemoryMemoryStore()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


def memory_with(store, embedder, *answers, min_similarity=0.2) -> LongTermMemory:
    llm = FakeLLM(by_system={MEMORY_SYSTEM: list(answers)})
    return LongTermMemory(store, embedder, llm, min_similarity)


def stored(store, embedder, traveller, kind, text) -> int:
    [embedding] = embedder.embed([text])
    return store.add(traveller, kind, text, embedding, source="earlier words")


def texts(memories) -> list[str]:
    return [m.text for m in memories]


# --- recall ------------------------------------------------------------------


def test_recall_gives_every_preference_and_only_the_places_near_the_request(store, embedder):
    stored(store, embedder, ME, "preference", "Vegetarian; eats no meat or fish")
    stored(store, embedder, ME, "preference", "Dislikes flights before 8 am")
    stored(store, embedder, ME, "place", "Loved the houseboat stay in Alleppey, Kerala")
    stored(store, embedder, ME, "place", "Wants to see the temples of Kyoto")
    memory = memory_with(store, embedder)

    found = memory.recall(ME, "Plan 5 days in Kerala from Delhi")

    # Preferences share no words with the request and still come back: they
    # apply to every trip. Of the places, only Kerala's.
    assert texts(found) == [
        "Dislikes flights before 8 am",
        "Vegetarian; eats no meat or fish",
        "Loved the houseboat stay in Alleppey, Kerala",
    ]
    assert found[-1].similarity > 0.2


def test_a_place_below_the_cut_off_is_logged_but_not_recalled(store, embedder, caplog):
    stored(store, embedder, ME, "place", "Loved the houseboat stay in Alleppey, Kerala")
    memory = memory_with(store, embedder, min_similarity=0.9)

    with caplog.at_level(logging.INFO, logger="app.agent.long_term_memory"):
        found = memory.recall(ME, "Plan 5 days in Kerala from Delhi")

    assert found == []
    assert "not recalled (cut-off 0.90): Loved the houseboat" in caplog.text


def test_recall_never_crosses_travellers(store, embedder):
    stored(store, embedder, SOMEONE_ELSE, "preference", "Vegetarian; eats no meat or fish")
    stored(store, embedder, SOMEONE_ELSE, "place", "Loved Kerala")

    assert memory_with(store, embedder).recall(ME, "A week in Kerala") == []


def test_the_most_recently_seen_preference_comes_first(store, embedder):
    first = stored(store, embedder, ME, "preference", "Vegetarian")
    stored(store, embedder, ME, "preference", "Prefers a relaxed pace")
    store.seen_again(ME, first)

    assert texts(memory_with(store, embedder).recall(ME, "Goa")) == [
        "Vegetarian",
        "Prefers a relaxed pace",
    ]


# --- remember ----------------------------------------------------------------


def test_remember_keeps_what_the_words_say_about_the_traveller(store, embedder, trip_request):
    memory = memory_with(
        store, embedder, answer(remember=[("preference", "Vegetarian; eats no meat or fish")])
    )
    trip = sample_planned_trip(trip_request)

    update = memory.remember(ME, "5 days in Lisbon, we're vegetarian", trip)

    assert texts(update.remember) == ["Vegetarian; eats no meat or fish"]
    assert texts(store.list_all(ME)) == ["Vegetarian; eats no meat or fish"]
    call = memory._llm.calls[0]
    assert call["schema"] is MemoryUpdate
    assert '"5 days in Lisbon, we\'re vegetarian"' in call["user"]
    assert "(a new trip request)" in call["user"]
    assert "(nothing yet)" in call["user"]


def test_the_model_is_shown_what_is_already_remembered(store, embedder, trip_request):
    known = stored(store, embedder, ME, "preference", "Vegetarian")
    memory = memory_with(store, embedder, answer())

    memory.remember(ME, "more time on day 2", sample_planned_trip(trip_request, version=2))

    prompt = memory._llm.calls[0]["user"]
    assert f"[{known}] (preference) Vegetarian" in prompt
    assert "(a change to the planned trip)" in prompt


def test_nothing_worth_remembering_adds_nothing(store, embedder, trip_request):
    memory = memory_with(store, embedder, answer())

    memory.remember(ME, "more activities on day 3", sample_planned_trip(trip_request))

    assert store.list_all(ME) == []
    assert len(embedder.calls) == 1  # the words only; there was nothing to embed after


def test_the_same_fact_again_is_counted_not_copied(store, embedder, trip_request):
    known = stored(store, embedder, ME, "preference", "Vegetarian; eats no meat or fish")
    memory = memory_with(
        store, embedder, answer(remember=[("preference", "vegetarian, eats no meat or fish")])
    )

    memory.remember(ME, "veg food only please", sample_planned_trip(trip_request))

    assert [m.id for m in store.list_all(ME)] == [known]
    assert store.times_seen(known) == 2


def test_a_changed_fact_replaces_the_old_one(store, embedder, trip_request):
    old = stored(store, embedder, ME, "preference", "Vegetarian; eats no meat or fish")
    memory = memory_with(
        store,
        embedder,
        answer(remember=[("preference", "Eats fish but no meat")], forget=[old]),
    )

    memory.remember(ME, "I eat fish now", sample_planned_trip(trip_request))

    assert texts(store.list_all(ME)) == ["Eats fish but no meat"]


def test_only_facts_the_model_was_shown_can_be_forgotten(store, embedder, trip_request):
    theirs = stored(store, embedder, SOMEONE_ELSE, "preference", "Vegetarian")
    mine = stored(store, embedder, ME, "place", "Wants to see the temples of Kyoto")
    # Kyoto shares no words with the request, so it isn't shown to the model.
    memory = memory_with(store, embedder, answer(forget=[theirs, mine, 999]))

    memory.remember(ME, "3 days in Goa", sample_planned_trip(trip_request))

    assert texts(store.list_all(SOMEONE_ELSE)) == ["Vegetarian"]
    assert texts(store.list_all(ME)) == ["Wants to see the temples of Kyoto"]


def test_each_fact_keeps_the_words_it_came_from(store, embedder, trip_request):
    memory = memory_with(store, embedder, answer(remember=[("place", "Wants to see Hampi")]))

    memory.remember(ME, "someday Hampi, but Goa for now", sample_planned_trip(trip_request))

    [row] = store._rows.values()
    assert (row.kind, row.source) == ("place", "someday Hampi, but Goa for now")


# --- in the background ---------------------------------------------------------


def test_remembering_without_a_traveller_id_does_nothing(store, embedder, trip_request):
    memory = memory_with(store, embedder)

    assert remember_in_background(None, "vegetarian", sample_planned_trip(trip_request),
                                  memory) is None
    assert embedder.calls == []


def test_remembering_runs_on_its_own_thread(store, embedder, trip_request):
    memory = memory_with(store, embedder, answer(remember=[("preference", "Vegetarian")]))

    thread = remember_in_background(ME, "we're vegetarian", sample_planned_trip(trip_request),
                                    memory)
    thread.join(5)

    assert texts(store.list_all(ME)) == ["Vegetarian"]


def test_a_failure_while_remembering_is_logged_not_raised(store, embedder, trip_request,
                                                          caplog):
    memory = memory_with(store, embedder, "not json")

    with caplog.at_level(logging.ERROR, logger="app.agent.long_term_memory"):
        thread = remember_in_background(ME, "vegetarian", sample_planned_trip(trip_request),
                                        memory)
        thread.join(5)

    assert "couldn't remember anything from trip abc123" in caplog.text
    assert store.list_all(ME) == []


# --- in the prompts --------------------------------------------------------------


def test_every_prompt_that_describes_the_request_includes_what_was_remembered(trip_request):
    request = trip_request.model_copy(
        update={"remembered": ["Vegetarian", "Dislikes flights before 8 am"]}
    )

    described = describe_request(request)

    assert (
        "Known about this traveller from earlier trips (where this request says "
        "otherwise, the request wins): Vegetarian; Dislikes flights before 8 am"
    ) in described
    assert "Known about" not in describe_request(trip_request)


# --- the store's arithmetic -----------------------------------------------------


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [2, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 3]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0


def test_vectors_go_to_postgres_in_pgvector_text_form():
    assert vector_literal([0.5, -1, 2.25]) == "[0.5,-1.0,2.25]"


def test_remembering_is_recorded_as_its_own_run_tied_to_the_trip(store, embedder,
                                                                 trip_request):
    from types import SimpleNamespace

    from app.usage import record_chat
    from app.usage_store import get_usage_store

    class MeteredLLM(FakeLLM):
        def complete(self, **kwargs):
            record_chat("gpt-4o-mini", SimpleNamespace(
                prompt_tokens=500, completion_tokens=40, prompt_tokens_details=None))
            return super().complete(**kwargs)

    memory = LongTermMemory(store, embedder, MeteredLLM(by_system={MEMORY_SYSTEM: [answer()]}),
                            min_similarity=0.2)

    remember_in_background(ME, "we're vegetarian", sample_planned_trip(trip_request),
                           memory).join(5)

    [row] = get_usage_store().rows
    assert (row.run, row.step, row.trip_id) == ("memory:abc123", "remember", "abc123")
