from datetime import date

import pytest
from conftest import sample_planned_trip
from fastapi.testclient import TestClient

from app.main import app
from app.models.itinerary import TripRequest
from app.store import get_store


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health_reports_the_configured_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["provider"] == "mock"
    assert body["store"] == "memory"


def test_root_serves_the_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "prompt-form" in response.text


def test_static_assets_are_served(client):
    css = client.get("/static/style.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200
    assert js.status_code == 200
    assert "text/css" in css.headers["content-type"]


def test_root_is_not_in_the_openapi_schema(client):
    schema = client.get("/openapi.json").json()
    assert "/" not in schema["paths"]


def test_plan_rejects_backwards_dates(client):
    response = client.post(
        "/trips/plan",
        json={"start_date": "2026-04-13", "end_date": "2026-04-10", "travelers": 2},
    )
    assert response.status_code == 422


def test_unknown_trip_is_a_404(client):
    assert client.get("/trips/nope").status_code == 404


def test_saved_trips_are_retrievable(client, trip_request):
    get_store().save(sample_planned_trip(trip_request))

    body = client.get("/trips/abc123").json()
    assert body["itinerary"]["destination"] == "Lisbon, Portugal"
    assert any(t["id"] == "abc123" for t in client.get("/trips").json()["trips"])


def test_planning_failure_surfaces_as_502(client, monkeypatch):
    from app.agent.planner import PlanningError

    def boom(_payload):
        raise PlanningError("never submitted an itinerary")

    monkeypatch.setattr("app.api.routes.trips.plan_trip", boom)

    response = client.post(
        "/trips/plan",
        json={
            "start_date": "2026-04-10",
            "end_date": "2026-04-12",
            "travelers": 1,
            "destination": "Rome, Italy",
        },
    )
    assert response.status_code == 502
    assert "never submitted" in response.json()["detail"]


def test_trip_request_rejects_absurd_durations():
    with pytest.raises(ValueError, match="60 days"):
        TripRequest(start_date=date(2026, 1, 1), end_date=date(2026, 6, 1))


def test_plan_from_prompt_delegates_to_the_parser_and_planner(client, trip_request, monkeypatch):
    trip = sample_planned_trip(trip_request)
    monkeypatch.setattr(
        "app.api.routes.trips.plan_trip_from_prompt",
        lambda prompt, **kwargs: trip if prompt else None,
    )

    response = client.post("/trips/plan-from-prompt", json={"prompt": "Dubai for 5 days"})

    assert response.status_code == 200
    assert response.json()["trip"]["id"] == trip.id


def test_plan_from_prompt_rejects_an_unparseable_request(client, monkeypatch):
    from app.agent.prompt_parser import PromptParseError

    def boom(_prompt, **kwargs):
        raise PromptParseError("no destination or dates in that at all")

    monkeypatch.setattr("app.api.routes.trips.plan_trip_from_prompt", boom)

    response = client.post("/trips/plan-from-prompt", json={"prompt": "???"})

    assert response.status_code == 422
    assert "couldn't understand" in response.json()["detail"].lower()


def test_plan_from_prompt_passes_the_checkboxes_through(client, trip_request, monkeypatch):
    seen = {}

    def fake(prompt, **kwargs):
        seen.update(kwargs)
        return sample_planned_trip(trip_request)

    monkeypatch.setattr("app.api.routes.trips.plan_trip_from_prompt", fake)

    client.post(
        "/trips/plan-from-prompt",
        json={"prompt": "Goa for 3 days", "include_flights": True, "include_hotels": False},
    )

    assert seen["include_flights"] is True
    assert seen["include_hotels"] is False


def test_plan_from_prompt_includes_both_when_a_caller_does_not_say(
    client, trip_request, monkeypatch
):
    """Callers that predate the checkboxes still get the full plan."""
    seen = {}

    def fake(prompt, **kwargs):
        seen.update(kwargs)
        return sample_planned_trip(trip_request)

    monkeypatch.setattr("app.api.routes.trips.plan_trip_from_prompt", fake)

    client.post("/trips/plan-from-prompt", json={"prompt": "Goa for 3 days"})

    assert seen == {
        "include_flights": True,
        "include_hotels": True,
        "start_date": None,
        "end_date": None,
    }


def test_plan_from_prompt_rejects_an_empty_prompt(client):
    response = client.post("/trips/plan-from-prompt", json={"prompt": ""})
    assert response.status_code == 422


# --- calendar dates ----------------------------------------------------------


def _in_days(n: int) -> str:
    return date.fromordinal(date.today().toordinal() + n).isoformat()


def test_plan_from_prompt_passes_picked_dates_through(client, trip_request, monkeypatch):
    seen = {}

    def fake(prompt, **kwargs):
        seen.update(kwargs)
        return sample_planned_trip(trip_request)

    monkeypatch.setattr("app.api.routes.trips.plan_trip_from_prompt", fake)

    client.post(
        "/trips/plan-from-prompt",
        json={"prompt": "Goa", "start_date": _in_days(10), "end_date": _in_days(14)},
    )

    assert seen["start_date"] == date.fromisoformat(_in_days(10))
    assert seen["end_date"] == date.fromisoformat(_in_days(14))


@pytest.mark.parametrize(
    "dates",
    [
        {"start_date": _in_days(10)},  # only one of the pair
        {"end_date": _in_days(10)},
        {"start_date": _in_days(10), "end_date": _in_days(9)},  # end before start
        {"start_date": _in_days(-1), "end_date": _in_days(3)},  # starts in the past
        {"start_date": _in_days(1), "end_date": _in_days(62)},  # 61 nights
    ],
)
def test_plan_from_prompt_rejects_bad_picked_dates(client, monkeypatch, dates):
    def never_called(*args, **kwargs):
        raise AssertionError("planning should not start")

    monkeypatch.setattr("app.api.routes.trips.plan_trip_from_prompt", never_called)

    response = client.post("/trips/plan-from-prompt", json={"prompt": "Goa"} | dates)

    assert response.status_code == 422


def test_plan_from_prompt_accepts_the_longest_allowed_trip(client, trip_request, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.trips.plan_trip_from_prompt",
        lambda prompt, **kwargs: sample_planned_trip(trip_request),
    )

    response = client.post(
        "/trips/plan-from-prompt",
        json={"prompt": "Goa", "start_date": _in_days(1), "end_date": _in_days(61)},
    )

    assert response.status_code == 200


def test_the_page_has_the_date_pickers(client):
    html = client.get("/").text
    assert 'id="start-date"' in html
    assert 'id="end-date"' in html
    assert 'id="include-restaurants"' in html


# --- revisions and history ---------------------------------------------------


def test_revise_saves_a_new_version_and_keeps_the_old_one(client, trip_request, monkeypatch):
    original = sample_planned_trip(trip_request, trip_id="rev-v1", thread_id="rev")
    get_store().save(original)

    def fake_revise(previous, change_request):
        return sample_planned_trip(
            trip_request,
            trip_id="rev-v2",
            thread_id=previous.thread_id,
            version=previous.version + 1,
            change_note=change_request,
        )

    monkeypatch.setattr("app.api.routes.trips.revise_trip", fake_revise)

    response = client.post("/trips/rev/revise", json={"change_request": "more on day 3"})

    assert response.status_code == 200
    body = response.json()["trip"]
    assert body["version"] == 2
    assert body["thread_id"] == "rev"
    assert body["change_note"] == "more on day 3"
    assert client.get("/trips/rev-v1").status_code == 200  # original still there


def test_a_revision_with_a_traveller_id_is_remembered(client, trip_request, monkeypatch):
    get_store().save(sample_planned_trip(trip_request, trip_id="mem-v1", thread_id="mem"))
    revised = sample_planned_trip(trip_request, trip_id="mem-v2", thread_id="mem", version=2)
    remembered = []
    monkeypatch.setattr("app.api.routes.trips.revise_trip", lambda previous, change: revised)
    monkeypatch.setattr(
        "app.api.routes.trips.remember_in_background", lambda *args: remembered.append(args)
    )

    response = client.post(
        "/trips/mem/revise",
        json={"change_request": "no early flights, ever"},
        headers={"X-Traveller-Id": "browser-1234"},
    )

    assert response.status_code == 200
    [(traveller_id, words, trip)] = remembered
    assert (traveller_id, words, trip.id) == ("browser-1234", "no early flights, ever", "mem-v2")


def test_revise_builds_on_the_latest_version(client, trip_request, monkeypatch):
    for n in (1, 2):
        get_store().save(
            sample_planned_trip(
                trip_request, trip_id=f"l-v{n}", thread_id="latest", version=n
            )
        )
    seen = {}

    def fake_revise(previous, change_request):
        seen["version"] = previous.version
        return sample_planned_trip(
            trip_request, trip_id="l-v3", thread_id="latest", version=previous.version + 1
        )

    monkeypatch.setattr("app.api.routes.trips.revise_trip", fake_revise)

    client.post("/trips/latest/revise", json={"change_request": "again"})

    assert seen["version"] == 2


def test_revise_on_an_unknown_thread_is_a_404(client):
    response = client.post("/trips/nope/revise", json={"change_request": "more on day 3"})
    assert response.status_code == 404


def test_revise_rejects_an_empty_change_request(client, trip_request):
    get_store().save(sample_planned_trip(trip_request, trip_id="e-v1", thread_id="empty"))

    response = client.post("/trips/empty/revise", json={"change_request": ""})

    assert response.status_code == 422


def test_revision_failure_surfaces_as_502(client, trip_request, monkeypatch):
    from app.agent.reviser import RevisionError

    get_store().save(sample_planned_trip(trip_request, trip_id="f-v1", thread_id="fails"))

    def boom(previous, change_request):
        raise RevisionError("gave up after 3 attempt(s)")

    monkeypatch.setattr("app.api.routes.trips.revise_trip", boom)

    response = client.post("/trips/fails/revise", json={"change_request": "more on day 3"})

    assert response.status_code == 502
    assert "could not be applied" in response.json()["detail"]


def test_a_declined_revision_is_a_422_with_the_reason_and_saves_nothing(
    client, trip_request, monkeypatch
):
    from app.agent.reviser import RevisionDeclined

    get_store().save(sample_planned_trip(trip_request, trip_id="d-v1", thread_id="declined"))

    def decline(previous, change_request):
        raise RevisionDeclined("Rameshwaram is too far for the days left.")

    monkeypatch.setattr("app.api.routes.trips.revise_trip", decline)

    response = client.post("/trips/declined/revise", json={"change_request": "add rameshwaram"})

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Couldn't apply this change: Rameshwaram is too far for the days left."
    )
    versions = client.get("/trips/declined/history").json()["versions"]
    assert [v["version"] for v in versions] == [1]


def test_history_returns_every_version_oldest_first(client, trip_request):
    for n in (1, 2, 3):
        get_store().save(
            sample_planned_trip(
                trip_request,
                trip_id=f"h-v{n}",
                thread_id="hist",
                version=n,
                change_note=None if n == 1 else f"change {n}",
            )
        )

    body = client.get("/trips/hist/history").json()

    assert body["thread_id"] == "hist"
    assert [v["version"] for v in body["versions"]] == [1, 2, 3]
    assert body["versions"][0]["change_note"] is None
    assert body["versions"][2]["change_note"] == "change 3"


def test_history_on_an_unknown_thread_is_a_404(client):
    assert client.get("/trips/nope/history").status_code == 404


# --- POST /ask ---------------------------------------------------------------


def test_ask_returns_a_places_answer_and_saves_nothing(client, monkeypatch):
    from app.agent.assistant import Answer
    from app.models.maps import PlacesAnswer

    before = len(get_store().list_all())
    monkeypatch.setattr(
        "app.api.routes.ask.answer_prompt",
        lambda prompt, **kw: Answer(
            kind="places", places=PlacesAnswer(query="q", summary="s", places=[])
        ),
    )

    response = client.post("/ask", json={"prompt": "best places to eat in Puri"})

    assert response.status_code == 200
    assert response.json()["kind"] == "places"
    assert response.json()["places"]["summary"] == "s"
    assert len(get_store().list_all()) == before


def test_ask_saves_a_planned_trip(client, trip_request, monkeypatch):
    from app.agent.assistant import Answer

    trip = sample_planned_trip(trip_request, trip_id="ask-trip")
    monkeypatch.setattr(
        "app.api.routes.ask.answer_prompt", lambda prompt, **kw: Answer(kind="trip", trip=trip)
    )

    response = client.post("/ask", json={"prompt": "4 days in Lisbon"})

    assert response.json()["kind"] == "trip"
    assert client.get("/trips/ask-trip").status_code == 200


def test_ask_passes_the_pages_choices_through(client, trip_request, monkeypatch):
    from app.agent.assistant import Answer

    seen = {}

    def fake(prompt, **kwargs):
        seen.update(kwargs)
        return Answer(kind="trip", trip=sample_planned_trip(trip_request, trip_id="ask-2"))

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", fake)

    client.post(
        "/ask",
        json={
            "prompt": "Goa",
            "include_flights": True,
            "include_hotels": False,
            "start_date": _in_days(5),
            "end_date": _in_days(8),
        },
    )

    assert seen["include_flights"] is True
    assert seen["include_hotels"] is False
    assert seen["include_restaurants"] is False  # off unless asked for
    assert seen["start_date"] == date.fromisoformat(_in_days(5))


def test_ask_passes_the_restaurants_box_through(client, trip_request, monkeypatch):
    from app.agent.assistant import Answer

    seen = {}

    def fake(prompt, **kwargs):
        seen.update(kwargs)
        return Answer(kind="trip", trip=sample_planned_trip(trip_request, trip_id="ask-3"))

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", fake)

    client.post("/ask", json={"prompt": "Kerala", "include_restaurants": True})

    assert seen["include_restaurants"] is True


def test_ask_turns_a_maps_failure_into_a_502(client, monkeypatch):
    from app.providers.google_maps import GoogleMapsError

    def boom(prompt, **kwargs):
        raise GoogleMapsError("Google Maps refused the request.")

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", boom)

    response = client.post("/ask", json={"prompt": "cafes in Puri"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Google Maps: Google Maps refused the request."


def test_ask_turns_a_parse_failure_into_a_422(client, monkeypatch):
    from app.agent.prompt_parser import PromptParseError

    def boom(prompt, **kwargs):
        raise PromptParseError("no destination was named.")

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", boom)

    response = client.post("/ask", json={"prompt": "plan me something"})

    assert response.status_code == 422
    assert "no destination was named" in response.json()["detail"]


def test_ask_turns_a_refused_request_into_a_422_with_the_reason(client, monkeypatch):
    from app.agent.prompt_parser import RequestRefused

    def refuse(prompt, **kw):
        raise RequestRefused("not_travel", "This only plans trips. It asks for a poem.")

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", refuse)

    response = client.post("/ask", json={"prompt": "write me a poem"})

    assert response.status_code == 422
    assert response.json()["detail"] == "This only plans trips. It asks for a poem."


# --- the usage ledger ----------------------------------------------------------------


def test_a_revisions_calls_are_recorded_as_one_run_tied_to_the_new_version(
    client, trip_request, monkeypatch
):
    from types import SimpleNamespace

    from app.usage import record_chat
    from app.usage_store import get_usage_store

    get_store().save(sample_planned_trip(trip_request, trip_id="u-v1", thread_id="u"))

    def fake_revise(previous, change):
        record_chat("gpt-4o", SimpleNamespace(prompt_tokens=2000, completion_tokens=300,
                                              prompt_tokens_details=None))
        return sample_planned_trip(trip_request, trip_id="u-v2", thread_id="u", version=2)

    monkeypatch.setattr("app.api.routes.trips.revise_trip", fake_revise)

    response = client.post("/trips/u/revise", json={"change_request": "add a beach day"})

    assert response.status_code == 200
    [row] = [r for r in get_usage_store().rows if r.model == "gpt-4o"]
    assert row.run.startswith("revision:")
    assert row.trip_id == "u-v2"


def test_asks_calls_are_recorded_as_one_run_tied_to_its_trip(client, trip_request,
                                                             monkeypatch):
    from types import SimpleNamespace

    from app.agent.assistant import Answer
    from app.usage import record_chat
    from app.usage_store import get_usage_store

    def fake_answer(prompt, **kw):
        record_chat("gpt-4o-mini", SimpleNamespace(prompt_tokens=1000, completion_tokens=100,
                                                   prompt_tokens_details=None))
        return Answer(kind="trip", trip=sample_planned_trip(trip_request, trip_id="ask-u"))

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", fake_answer)

    client.post("/ask", json={"prompt": "4 days in Lisbon"})

    [row] = get_usage_store().rows
    assert row.run.startswith("ask:")
    assert row.trip_id == "ask-u"


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/ask", {"prompt": "4 days in Lisbon"}),
        ("/trips/b/revise", {"change_request": "add a beach day"}),
    ],
)
def test_a_plan_past_its_token_budget_is_a_503_and_saves_nothing(
    endpoint, body, client, trip_request, monkeypatch
):
    from types import SimpleNamespace

    from app.core.config import get_settings
    from app.usage import check_token_budget, record_chat

    get_store().save(sample_planned_trip(trip_request, trip_id="b-v1", thread_id="b"))
    settings = get_settings().model_copy(update={"plan_token_budget": 1500})
    monkeypatch.setattr("app.api.routes.ask.get_settings", lambda: settings)
    monkeypatch.setattr("app.api.routes.trips.get_settings", lambda: settings)

    def two_calls(*args, **kwargs):
        for _ in range(2):  # the second would take the run to 2,000
            check_token_budget()
            record_chat("gpt-4o-mini", SimpleNamespace(
                prompt_tokens=900, completion_tokens=100, prompt_tokens_details=None))
        raise AssertionError("the second call was sent")

    monkeypatch.setattr("app.api.routes.ask.answer_prompt", two_calls)
    monkeypatch.setattr("app.api.routes.trips.revise_trip", two_calls)

    response = client.post(endpoint, json=body)

    assert response.status_code == 503
    assert "it had used 1,000 of its 1,500 OpenAI tokens" in response.json()["detail"]
    assert [trip.id for trip in get_store().list_versions("b")] == ["b-v1"]
