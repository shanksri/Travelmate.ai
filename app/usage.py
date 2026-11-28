"""What every OpenAI call costs: tokens and dollars, recorded as each call
returns, in the usage ledger (app/usage_store.py).

`OpenAILLM` (app/agent/llm.py) and `OpenAIEmbedder` (app/embeddings.py)
call `record_chat` / `record_embedding` after every call, so nothing that
spends tokens goes unrecorded, wherever it runs. Each row is labelled with:

- the step that made the call: the top-level graph step it ran in
  (`plan_route`, `itinerary_agent`…), taken from LangGraph's own config.
  A call inside the itinerary agent's subgraph counts as `itinerary_agent`.
- the run: whatever `usage_scope(...)` set around the work. The job sets
  `job:<id>` once (app/jobs.py), and it reaches every step, the parallel
  ones and the subgraph too: LangGraph runs steps in a copy of the caller's
  context, which carries the label along.

A streamed answer reports its tokens only in its last chunk (OpenAI's
`stream_options={"include_usage": True}`), so one stopped early, by the
Stop button, records nothing: OpenAI bills what it wrote, which the
response never says.

A run can also have a token budget (`usage_scope(..., token_budget=N)`,
`TRAVELMATE_PLAN_TOKEN_BUDGET`). `OpenAILLM` asks `check_token_budget()`
before every chat call, and a call is refused, never sent, when the run has
spent its budget, or when it would likely pass it: a step's next call is
expected to cost what that step's last one did, which is exactly what a
retry is. The plan then stops with `TokenBudgetExceeded`. It's a budget,
not an exact cap: the call that crosses the line has already been sent and
finishes, and two parallel steps can both start a call with room for one.
Embeddings count towards it but are never refused (a few dozen tokens each).

This module sits in app/, not app/agent/: the agent package's own import
pulls in the whole graph, which would make a cycle with app/embeddings.py.
"""

import logging
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from langgraph.config import get_config

from app.usage_store import UsageRow, get_usage_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    output: float


# List prices (developers.openai.com/api/docs/pricing), checked 2026-11-29.
# Only for the record; update if they change. Matched by the longest name a
# model's name starts with, so "gpt-4o-mini-2024-07-18" is priced as
# gpt-4o-mini, not gpt-4o.
PRICES = {
    "gpt-4o-mini": Price(input=0.15, cached_input=0.075, output=0.60),
    "gpt-4o": Price(input=2.50, cached_input=1.25, output=10.00),
    "text-embedding-3-small": Price(input=0.02, cached_input=0.02, output=0.0),
    "text-embedding-3-large": Price(input=0.13, cached_input=0.13, output=0.0),
}


def price_for(model: str) -> Price | None:
    for name in sorted(PRICES, key=len, reverse=True):
        if model.startswith(name):
            return PRICES[name]
    return None


def cost_usd(
    model: str, input_tokens: int, cached_input_tokens: int = 0, output_tokens: int = 0
) -> float | None:
    """What a call cost, or None for a model with no price."""
    price = price_for(model)
    if price is None:
        return None
    uncached = input_tokens - cached_input_tokens
    return (
        uncached * price.input
        + cached_input_tokens * price.cached_input
        + output_tokens * price.output
    ) / 1_000_000


class TokenBudgetExceeded(Exception):
    """A run had no room in its token budget for another call, so the call
    wasn't sent."""

    def __init__(self, run: str | None, budget: int, spent: int, estimate: int) -> None:
        self.run, self.budget, self.spent, self.estimate = run, budget, spent, estimate
        reason = f"it had used {spent:,} of its {budget:,} OpenAI tokens"
        if spent < budget:
            reason += f", and the next call would need about {estimate:,} more"
        super().__init__(reason)


@dataclass
class _Spend:
    """What one run has spent so far. Shared by every step of the run: the
    copies of the context LangGraph runs steps in hold this same object."""

    tokens: int = 0
    # The tokens of each step's latest call, to expect its next one to cost.
    last_call: dict[str, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, step: str, tokens: int) -> None:
        with self.lock:
            self.tokens += tokens
            self.last_call[step] = tokens


@dataclass(frozen=True)
class _Scope:
    run: str | None
    trip_id: str | None = None
    # Used when a call isn't made inside a graph step.
    step: str | None = None
    # Tokens in and out the run may spend; None for no limit.
    token_budget: int | None = None
    spend: _Spend = field(default_factory=_Spend, compare=False)


_scope: ContextVar[_Scope | None] = ContextVar("usage_scope", default=None)


@contextmanager
def usage_scope(
    run: str,
    *,
    trip_id: str | None = None,
    step: str | None = None,
    token_budget: int | None = None,
) -> Iterator[None]:
    """Label every call made inside this block (and in the graph steps it
    runs) as belonging to `run`. With a `token_budget` (0 or None: none),
    calls stop once the run's calls have used it up."""
    token = _scope.set(_Scope(run, trip_id, step, token_budget or None))
    try:
        yield
    finally:
        _scope.reset(token)


def check_token_budget() -> None:
    """Raise `TokenBudgetExceeded` if the current run has no room for
    another call: it has spent its budget, or the calling step's last call,
    made again, would take it past. Called before every chat call."""
    scope = _scope.get()
    if scope is None or scope.token_budget is None:
        return
    step = _step(scope)
    with scope.spend.lock:
        spent = scope.spend.tokens
        estimate = scope.spend.last_call.get(step, 0)
    if spent >= scope.token_budget or spent + estimate > scope.token_budget:
        logger.warning(
            "usage: %s stopped at its token budget: %s's next call (about %d tokens) "
            "refused with %d of %d spent",
            scope.run, step, estimate, spent, scope.token_budget,
        )
        raise TokenBudgetExceeded(scope.run, scope.token_budget, spent, estimate)


def _step(scope: _Scope | None) -> str:
    """The top-level graph step making the call. Its checkpoint namespace
    starts with that step's name, even from inside a subgraph:
    "itinerary_agent:<id>|write_days:<id>"."""
    try:
        metadata = get_config().get("metadata", {})
    except RuntimeError:  # not inside a graph step
        return (scope.step if scope else None) or "outside a graph"
    namespace = metadata.get("langgraph_checkpoint_ns") or ""
    return namespace.split("|")[0].split(":")[0] or metadata.get("langgraph_node") or "graph"


def record_chat(model: str, usage) -> None:
    """Record one chat completion's `usage`. Never raises."""
    if usage is None:
        return
    details = getattr(usage, "prompt_tokens_details", None)
    _record(
        "chat", model, usage.prompt_tokens, getattr(details, "cached_tokens", 0) or 0,
        usage.completion_tokens,
    )


def record_embedding(model: str, usage) -> None:
    """Record one embeddings call's `usage`. Never raises."""
    if usage is None:
        return
    _record("embedding", model, usage.prompt_tokens, 0, 0)


def _record(kind, model, input_tokens, cached_input_tokens, output_tokens) -> None:
    try:
        scope = _scope.get()
        row = UsageRow(
            run=scope.run if scope else None,
            trip_id=scope.trip_id if scope else None,
            step=_step(scope),
            model=model,
            kind=kind,
            input_tokens=int(input_tokens),
            cached_input_tokens=int(cached_input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=cost_usd(model, input_tokens, cached_input_tokens, output_tokens),
        )
        if scope is not None:
            # Before the ledger write, so a broken ledger can't hide spending.
            scope.spend.add(row.step, row.input_tokens + row.output_tokens)
        logger.info(
            "usage: %s %s %s: %d in (%d cached) + %d out = %s",
            row.run or "-", row.step, model, row.input_tokens, row.cached_input_tokens,
            row.output_tokens, _dollars(row.cost_usd),
        )
        get_usage_store().add(row)
    except Exception:
        logger.warning("usage: couldn't record a %s call", model, exc_info=True)


def attach_trip(run: str, trip_id: str) -> None:
    """Note the trip `run` produced on its rows. Never raises."""
    try:
        get_usage_store().attach_trip(run, trip_id)
    except Exception:
        logger.warning("usage: couldn't attach trip %s to %s", trip_id, run, exc_info=True)


def _dollars(amount: float | None) -> str:
    return "unpriced" if amount is None else f"${amount:.4f}"


def summary(run: str) -> str | None:
    """One line on what a run spent, step by step; None if it made no calls."""
    try:
        rows = get_usage_store().for_run(run)
    except Exception:
        logger.warning("usage: couldn't read %s", run, exc_info=True)
        return None
    if not rows:
        return None
    by_step: dict[str, float] = defaultdict(float)
    for row in rows:
        by_step[row.step] += row.cost_usd or 0.0
    unpriced = sum(1 for row in rows if row.cost_usd is None)
    line = (
        f"{run}: {len(rows)} call(s), {sum(r.input_tokens for r in rows):,} tokens in "
        f"({sum(r.cached_input_tokens for r in rows):,} cached), "
        f"{sum(r.output_tokens for r in rows):,} out, "
        f"${sum(by_step.values()):.4f} ("
        + ", ".join(f"{step} ${cost:.4f}" for step, cost in by_step.items())
        + ")"
    )
    if unpriced:
        line += f"; {unpriced} call(s) on a model with no price"
    return line


def log_summary(run: str) -> None:
    line = summary(run)
    if line:
        logger.info("usage: %s", line)
