"""POST /ask — the prompt box's endpoint: a trip, places, or a route.

`POST /trips/plan-from-prompt` still plans a trip from any sentence, for
callers that only want trips. This one lets the sentence decide.
"""

import uuid

from fastapi import APIRouter

from app.agent.assistant import Answer, answer_prompt
from app.api.errors import run_translating_errors
from app.api.schemas import PlanFromPromptRequest
from app.core.config import get_settings
from app.store import get_store
from app.usage import attach_trip, log_summary, usage_scope

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=Answer)
def ask(payload: PlanFromPromptRequest) -> Answer:
    """Defined `def`, not `async def`: a trip runs the whole agent graph, and
    a Maps answer makes a blocking MCP call — both belong in a worker thread.

    Only trips are saved. Places and routes are shown live: Google's terms
    for Maps Grounding Lite forbid storing its results.

    Its OpenAI calls are recorded as one run, `ask:<id>` (app/usage.py),
    with the per-plan token budget.
    """
    run = f"ask:{uuid.uuid4().hex[:12]}"
    try:
        with usage_scope(run, token_budget=get_settings().plan_token_budget):
            answer = run_translating_errors(
                lambda: answer_prompt(
                    payload.prompt,
                    include_flights=payload.include_flights,
                    include_hotels=payload.include_hotels,
                    include_restaurants=payload.include_restaurants,
                    start_date=payload.start_date,
                    end_date=payload.end_date,
                ),
                # "Couldn't understand that request: …", a 422.
                parse_errors=True,
            )
        if answer.trip is not None:
            get_store().save(answer.trip)
            attach_trip(run, answer.trip.id)
        return answer
    finally:
        log_summary(run)
