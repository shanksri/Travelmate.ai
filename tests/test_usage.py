"""The usage ledger: every OpenAI call recorded with its step, run, tokens
and cost. Responses are shaped like the OpenAI SDK's; nothing is sent."""

import logging
from types import SimpleNamespace
from typing import TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from app.agent.llm import OpenAILLM
from app.embeddings import OpenAIEmbedder
from app.usage import (
    TokenBudgetExceeded,
    check_token_budget,
    cost_usd,
    record_chat,
    summary,
    usage_scope,
)
from app.usage_store import get_usage_store


def chat_usage(prompt=1000, completion=200, cached=0):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def rows():
    return get_usage_store().rows


# --- prices ----------------------------------------------------------------------


def test_cost_is_worked_out_per_million_tokens():
    assert cost_usd("gpt-4o-mini", 1_000_000, 0, 1_000_000) == pytest.approx(0.15 + 0.60)
    assert cost_usd("gpt-4o", 1_000_000, 0, 100_000) == pytest.approx(2.50 + 1.00)
    assert cost_usd("text-embedding-3-small", 1_000_000) == pytest.approx(0.02)


def test_cached_input_is_billed_at_its_own_rate():
    # 1M in, half of it from OpenAI's prompt cache.
    assert cost_usd("gpt-4o-mini", 1_000_000, 500_000, 0) == pytest.approx(
        0.5 * 0.15 + 0.5 * 0.075
    )


def test_a_dated_model_name_gets_its_own_family_price_not_a_shorter_one():
    assert cost_usd("gpt-4o-mini-2024-07-18", 1_000_000) == pytest.approx(0.15)


def test_a_model_with_no_price_costs_none():
    assert cost_usd("some-new-model", 1000, 0, 1000) is None


# --- recording from the OpenAI wrappers --------------------------------------------


def _client(response):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))
    )


def test_every_completion_is_recorded():
    message = SimpleNamespace(content="A lovely trip.", refusal=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)],
                               usage=chat_usage(1000, 200, cached=400))

    with usage_scope("job:abc"):
        OpenAILLM(_client(response), model="gpt-4o-mini").complete(system="s", user="u")

    [row] = rows()
    assert (row.run, row.step, row.model, row.kind) == (
        "job:abc", "outside a graph", "gpt-4o-mini", "chat",
    )
    assert (row.input_tokens, row.cached_input_tokens, row.output_tokens) == (1000, 400, 200)
    assert row.cost_usd == pytest.approx((600 * 0.15 + 400 * 0.075 + 200 * 0.60) / 1e6)


def test_a_streamed_answer_asks_for_its_tokens_and_records_them_at_the_end():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)

        def chunk(text):
            return SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content=text, refusal=None))], usage=None)

        # The last chunk has no text, only the tokens.
        return iter([chunk('{"a"'), chunk(": 1}"),
                     SimpleNamespace(choices=[], usage=chat_usage(3000, 900))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    text = "".join(OpenAILLM(client, model="gpt-4o").stream(system="s", user="u"))

    assert text == '{"a": 1}'
    assert sent["stream_options"] == {"include_usage": True}
    [row] = rows()
    assert (row.model, row.input_tokens, row.output_tokens) == ("gpt-4o", 3000, 900)


def test_a_stream_stopped_early_records_nothing(caplog):
    def create(**kwargs):
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=str(i), refusal=None))], usage=None)
            for i in range(5)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chunks = OpenAILLM(client, model="gpt-4o-mini").stream(system="s", user="u")

    with caplog.at_level(logging.INFO, logger="app.agent.llm"):
        next(chunks)
        chunks.close()  # the Stop button

    assert rows() == []
    assert "none reported for a gpt-4o-mini answer stopped early" in caplog.text


def test_embeddings_are_recorded_too():
    response = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])],
        usage=SimpleNamespace(prompt_tokens=12, total_tokens=12),
    )
    client = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **kw: response))

    OpenAIEmbedder(client, "text-embedding-3-small").embed(["Interests: food"])

    [row] = rows()
    assert (row.kind, row.model, row.input_tokens, row.output_tokens) == (
        "embedding", "text-embedding-3-small", 12, 0,
    )
    assert row.cost_usd == pytest.approx(12 * 0.02 / 1e6)


def test_a_broken_ledger_never_breaks_the_call(monkeypatch, caplog):
    class Broken:
        def add(self, row):
            raise RuntimeError("database down")

    monkeypatch.setattr("app.usage.get_usage_store", lambda: Broken())
    message = SimpleNamespace(content="ok", refusal=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=chat_usage())

    with caplog.at_level(logging.WARNING, logger="app.usage"):
        answer = OpenAILLM(_client(response), model="gpt-4o-mini").complete(system="s", user="u")

    assert answer == "ok"
    assert "couldn't record a gpt-4o-mini call" in caplog.text


# --- which step made the call --------------------------------------------------------


class _State(TypedDict, total=False):
    done: bool


def _records(model):
    def node(state):
        record_chat(model, chat_usage())
        return {}

    return node


def test_a_call_is_counted_against_its_top_level_step_even_inside_a_subgraph():
    inner = StateGraph(_State)
    inner.add_node("write_days", _records("in-subgraph"))
    inner.add_edge(START, "write_days")
    inner.add_edge("write_days", END)
    subgraph = inner.compile()

    def itinerary_agent(state):
        subgraph.invoke({})
        return {}

    outer = StateGraph(_State)
    outer.add_node("flight_agent", _records("parallel-a"))
    outer.add_node("hotel_agent", _records("parallel-b"))
    outer.add_node("itinerary_agent", itinerary_agent)
    outer.add_edge(START, "flight_agent")
    outer.add_edge(START, "hotel_agent")
    outer.add_edge("flight_agent", "itinerary_agent")
    outer.add_edge("hotel_agent", "itinerary_agent")
    outer.add_edge("itinerary_agent", END)

    with usage_scope("job:xyz"):
        outer.compile().invoke({})

    by_model = {row.model: row for row in rows()}
    assert by_model["parallel-a"].step == "flight_agent"
    assert by_model["parallel-b"].step == "hotel_agent"
    assert by_model["in-subgraph"].step == "itinerary_agent"
    # The run's label reached the parallel steps and the subgraph.
    assert {row.run for row in rows()} == {"job:xyz"}


def test_outside_a_graph_the_scope_can_name_the_step():
    with usage_scope("memory:t1", trip_id="t1", step="remember"):
        record_chat("gpt-4o-mini", chat_usage())

    [row] = rows()
    assert (row.run, row.trip_id, row.step) == ("memory:t1", "t1", "remember")


# --- a run's summary -------------------------------------------------------------------


def test_a_runs_summary_adds_it_up_step_by_step():
    with usage_scope("job:sum"):
        record_chat("gpt-4o-mini", chat_usage(1_000_000, 0))
        record_chat("mystery-model", chat_usage(10, 10))
    record_chat("gpt-4o-mini", chat_usage())  # another run's

    line = summary("job:sum")

    assert line.startswith("job:sum: 2 call(s), 1,000,010 tokens in (0 cached), 10 out, $0.1500")
    assert "outside a graph $0.1500" in line
    assert line.endswith("; 1 call(s) on a model with no price")
    assert summary("job:nothing") is None


# --- the token budget ------------------------------------------------------------------


class _CountingClient:
    """Answers every call with the same `usage`, counting the calls sent."""

    def __init__(self, usage):
        self.sent = 0
        self._usage = usage
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent += 1
        message = SimpleNamespace(content="ok", refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=self._usage)


def test_once_a_run_has_spent_its_budget_no_further_call_is_sent():
    client = _CountingClient(chat_usage(900, 200))
    llm = OpenAILLM(client, model="gpt-4o-mini")

    with usage_scope("job:b", token_budget=1000):
        llm.complete(system="s", user="u")  # 1,100: the call that crosses it finishes
        with pytest.raises(TokenBudgetExceeded) as refused:
            llm.complete(system="s", user="u")
        with pytest.raises(TokenBudgetExceeded):
            next(llm.stream(system="s", user="u"))

    assert client.sent == 1
    assert str(refused.value) == "it had used 1,100 of its 1,000 OpenAI tokens"
    assert len(rows()) == 1


def test_a_step_may_not_repeat_a_call_that_would_take_the_run_past_its_budget():
    """A retry: the step's first attempt cost 6,000 tokens, so a second would
    take a 10,000-token run to 12,000. A step that hasn't called yet still
    may, with 4,000 left."""
    client = _CountingClient(chat_usage(5000, 1000))
    llm = OpenAILLM(client, model="gpt-4o-mini")
    refused = []

    def itinerary_agent(state):
        llm.complete(system="s", user="the first attempt")
        try:
            llm.complete(system="s", user="a retry")
        except TokenBudgetExceeded as exc:
            refused.append(exc)
        return {}

    def final_response_agent(state):
        llm.complete(system="s", user="a summary")
        return {}

    graph = StateGraph(_State)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("final_response_agent", final_response_agent)
    graph.add_edge(START, "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_response_agent")
    graph.add_edge("final_response_agent", END)

    with usage_scope("job:r", token_budget=10_000):
        graph.compile().invoke({})

    assert client.sent == 2
    [exc] = refused
    assert (exc.spent, exc.estimate) == (6000, 6000)
    assert str(exc) == (
        "it had used 6,000 of its 10,000 OpenAI tokens, "
        "and the next call would need about 6,000 more"
    )
    assert [row.step for row in rows()] == ["itinerary_agent", "final_response_agent"]


def test_calls_from_parallel_steps_spend_from_the_same_budget():
    graph = StateGraph(_State)
    graph.add_node("flight_agent", _records("a"))
    graph.add_node("hotel_agent", _records("b"))
    graph.add_edge(START, "flight_agent")
    graph.add_edge(START, "hotel_agent")
    graph.add_edge("flight_agent", END)
    graph.add_edge("hotel_agent", END)

    with usage_scope("job:p", token_budget=2400):
        graph.compile().invoke({})
        # 1,200 each, from two copies of the context.
        with pytest.raises(TokenBudgetExceeded) as refused:
            check_token_budget()

    assert refused.value.spent == 2400


def test_without_a_budget_nothing_is_refused():
    client = _CountingClient(chat_usage(900, 200))
    llm = OpenAILLM(client, model="gpt-4o-mini")

    with usage_scope("job:free", token_budget=0):  # the setting's "off"
        for _ in range(3):
            llm.complete(system="s", user="u")
    llm.complete(system="s", user="u")  # outside any run

    assert client.sent == 4


def test_a_broken_ledger_still_counts_against_the_budget(monkeypatch):
    class Broken:
        def add(self, row):
            raise RuntimeError("database down")

    monkeypatch.setattr("app.usage.get_usage_store", lambda: Broken())
    llm = OpenAILLM(_CountingClient(chat_usage(900, 200)), model="gpt-4o-mini")

    with usage_scope("job:b", token_budget=1000):
        llm.complete(system="s", user="u")
        with pytest.raises(TokenBudgetExceeded):
            llm.complete(system="s", user="u")
