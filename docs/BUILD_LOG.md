# Build log

Every step of this project so far, in order, with what changed and why.
[docs/ROADMAP.md](ROADMAP.md) says what was *planned*; this says what was
actually built, including the detours and the things that turned out to be
wrong. New steps get appended as features land — see
[Adding to this log](#adding-to-this-log) at the bottom.

Commit hashes are the authoritative record; `git show <hash>` has the full
reasoning for any step.

---

## Phase 1 — Foundation

### Step 1 · Scaffold the project (`593e423`, 2026-09-07)

First working version: a FastAPI app where **Claude** researched with travel
tools in a loop, then committed to a plan by calling a `submit_itinerary`
tool.

- Pydantic validated the plan **while the agent was still in the loop**, so a
  malformed itinerary came back as a correctable tool error rather than a 500
  later. *This pattern survived every rewrite since.*
- Travel data sat behind a `TravelProvider` Protocol from day one, with a
  seeded deterministic provider — so the system ran end-to-end with no
  third-party keys and tests never touched a network.
- `provider="live"` raised rather than quietly serving invented prices as real
  ones.

### Step 2 · Rebuild as a LangGraph multi-agent pipeline (`07024db`, 2026-09-07)

The single-loop agent was replaced with the shape from the roadmap diagram:

```
resolve_destination → [flight_agent ‖ hotel_agent] → itinerary_agent → final_response_agent
```

- LangGraph `StateGraph` with a shared `TravelState`; flight and hotel search
  run in parallel since neither depends on the other.
- **Deliberate simplification**: each node calls its provider function
  directly, then asks the LLM to reason over the results — rather than a full
  per-node tool-calling loop. Documented as a choice, not an oversight.
- LLM was **Groq / Llama 3** (`llama-3.3-70b-versatile`) at this point.
- Kept from the scaffold: domain models, the mock provider, the in-memory
  store, the FastAPI layer. `PlannedTrip.tool_calls` became `agent_trace`,
  since it now logged agent steps rather than tool names.

---

## Phase 2 — Real infrastructure

### Step 3 · Switch to OpenAI, add Postgres (`daf58e6`, 2026-09-07)

Two changes at the user's request, in one commit:

- **Groq → OpenAI.** The `LLM` Protocol meant every node and every test needed
  zero changes — only the three places that *construct or catch* the concrete
  client moved.
- **`SqlTripStore`** behind the same `TripStore` Protocol as the in-memory
  default. Each trip is one JSON row, not a normalized schema, so there's
  nothing to migrate when `PlannedTrip`'s shape changes.
- `docker-compose.yml` runs Postgres 16 on **host port 5433** — 5432 was
  already taken by another local project's container.
- Default stayed `TRAVELMATE_STORE=memory`: no infra needed, tests stay
  offline.

**Verified for real**, not just against SQLite unit tests: brought up the `db`
container, ran `SqlTripStore` against it, then ran the `api` container against
that same `db` over Docker's network and confirmed `/health` reported
`store=postgres`.

**Bug this surfaced**: a developer's local `.env` leaked into the test session
and hung pytest trying to reach a database that wasn't running. Fixed by
forcing `TRAVELMATE_STORE=memory` / `TRAVELMATE_PROVIDER=mock` via
`os.environ` in `tests/conftest.py` *before* any app module can cache a
`Settings` instance.

> **Security note** (`5a342f1`): real API keys were briefly pasted into
> `.env.example` (a tracked file) instead of `.env`. Moved to `.env`
> (gitignored) and `.env.example` restored to placeholders. **No secrets were
> ever committed.** `.env.example` stays placeholder-only.

---

## Phase 3 — Real external data

### Step 4 · Fetch clients for AviationStack and Tavily (`45af5cf`, 2026-09-07)

Real `httpx` clients — `fetch_flights` and `fetch_search` — reading
`AVIATION_API_KEY` / `TAVILY_API_KEY`.

**Verified against the real APIs, not written from docs**: both run standalone
via `python -m app.providers.<name>` and returned live data.

Deliberately **fetch-only**: neither implements `TravelProvider`, and
`TRAVELMATE_PROVIDER` stayed `mock`. (Still true today.)

### Step 5 · Normalize the fetched data (`2a3f998`, 2026-09-07)

`normalize_flights` / `normalize_search` turn each API's deeply-nested raw
response into small Pydantic models holding only what a planner would use —
flattened, real `datetime`s instead of ISO strings, noise dropped (terminal,
gate, codeshare, aircraft registration; favicon, raw_content, images).

**Kept separate from the fetch functions on purpose**: normalization is pure
and needs no network, so it's unit-testable against a saved sample response
without spending API quota — which matters on AviationStack's free tier.

### Step 6 · Test both clients (`a836739`, 2026-09-07)

Fetch tests mock `httpx` entirely (missing key, success, API-error payload,
HTTP error). Normalize tests run against a saved sample shaped exactly like a
real captured response.

### Step 7 · Real OpenAI function-calling demo (`303aee9`, 2026-09-08)

Four functions in `app/main.py` (`call_flight_agent` etc.) demonstrating
genuine LLM-driven tool use — `tools=[...]`, `tool_choice="auto"`, bound to
the real fetch clients.

**Unrelated to the LangGraph pipeline** — a standalone proof, guarded to only
run under `python -m app.main` so importing the app never fires it.

---

## Phase 4 — Making the output actually useful

### Step 8 · Fix the model default: `gpt-4` can't do JSON mode (`f90e148`, 2026-09-08)

**Found by actually running a trip.** `itinerary_agent` needs
`response_format={"type": "json_object"}`, but plain `gpt-4` rejects that
parameter with a 400 — the pipeline died at that exact step for *every*
request. Default changed to `gpt-4o-mini`.

Also fixed a stale `database_url` default still pointing at port 5432.

### Step 9 · Real flights and hotels on the itinerary (`3274d25`, 2026-09-08)

**The biggest single restructure.** Previously `flight_results` /
`hotel_results` only influenced the day plan, then were *discarded* — the
final `Itinerary` had no field for them, so `/trips/plan` could never tell you
what flight to take or where to stay.

- Three new models: `FlightLeg`, `LodgingOption`, `DraftItinerary` (just
  `{days, notes}` — all the LLM is now asked for).
- **Key design choice**: flights and lodging are built from real search
  results, never retyped by the LLM. The itinerary agent takes the cheapest of
  each and assembles the `Itinerary` **programmatically**, so
  `total_estimated_cost` is a real sum computed in code, not an LLM
  arithmetic guess.
- `flight_agent` now searches **both legs** — previously only outbound was
  ever searched, so a return flight was impossible even in principle.

**Bug found live**: `final_response_agent` narrated from `hotel_agent`'s
free-text recommendation ("Hotel Meridiana") while the itinerary's actual
structural pick was the cheapest option ("Casa Vista Hostel") — the summary
named a hotel that wasn't the one shown as selected. Fixed by having it read
**only the itinerary's own JSON**, and both agent prompts now say explicitly
that the cheapest option wins regardless of what they recommend.

**Two more live bugs**: a `UnicodeEncodeError` crash (`→`/`★` aren't in
Windows' legacy console codepage) and a LangSmith leak once `plan_trip.py`
started calling `load_dotenv()`.

---

## Phase 5 — The frontend

### Step 10 · Plain HTML/CSS/JS frontend (`8d0833a`, 2026-09-08)

A form POSTing to `/trips/plan`, rendering flights, the hotel list with the
selection marked, the day-by-day plan, notes and summary.

**No build step, no Node, no framework** — the user's explicit choice over
React+Vite. Served by FastAPI itself (`GET /` + `/static` mount), so
same-origin with no CORS.

All LLM/provider-sourced text is escaped before `innerHTML` — it comes from an
LLM and mock data, not something to trust into the DOM.

Also added `scripts/run_server.py`, after a dev-server launcher's cached
working directory went stale mid-session and `uvicorn app.main:app` silently
imported *an unrelated project's* same-named `app.main` on port 8000, with no
error.

### Step 11 · Raise `TRAVELMATE_MAX_TOKENS` (`18c9fa8`, 2026-09-15)

Reported failure: `"gave up after 3 attempt(s): ... not valid JSON: Expecting
value: line 531 column 22"`. JSON mode guarantees valid output **except** when
cut off by `max_tokens` mid-generation — the only way it can produce invalid
JSON at all. Raised 4096 → 16000 (under gpt-4o-mini's 16384 ceiling, and free
unless actually used).

Probabilistic, not deterministic — which is why it hadn't shown up earlier.

### Step 12 · Country-vs-city awareness, summary first (`3d45844`, 2026-09-15)

Two real complaints:

1. A bare `"Japan"` produced a generic single-city-flavoured plan, because the
   agent had no instruction to notice the difference between a country and a
   city. Now it decides **country/region vs. single city first**: a country
   splits days across 2-4 well-known cities in geographic order with lighter
   transition days; a city stays in its real neighbourhoods. Either way it
   uses real place names from its own knowledge.
2. The summary rendered *after* the whole day-by-day plan. Moved to the top in
   both the CLI and the frontend.

**Honest caveat recorded at the time**: this makes plans read like a
knowledgeable travel agent's suggestions, not live-verified facts.

### Step 13 · Dark theme + free-text planning (`91960c9`, 2026-09-15)

- Dark theme matching a reference screenshot the user shared.
- The structured form became a **single free-text prompt box**, backed by a
  genuinely new capability: `app/agent/prompt_parser.py` parses one sentence
  into a `TripRequest` via an LLM call, with the same retry-on-invalid shape
  as the itinerary agent. New endpoint `POST /trips/plan-from-prompt`.
- Missing dates resolve to defaults **computed in code**, not invented by the
  model.

**Two bugs found live**: an LLM returning explicit `null` for a field with a
documented default (Pydantic only applies defaults to *absent* keys — fixed
with a `model_validator(mode="before")`), and Starlette's `StaticFiles`
sending no `Cache-Control`, so browsers served stale JS with no revalidation
at all.

### Step 14 · Documentation pass (`08da058`, 2026-09-15)

Fixed stale config defaults in the README (`gpt-4`/`4096` were still
documented), added the missing sections, and started the "Known issues, and
what fixed them" section.

---

## Phase 6 — MCP (and one visibility fix)

### Step 15 · MCP client for Tavily's remote server (`b4ec1be`, 2026-09-17)

`app/providers/tavily_mcp.py` reaches Tavily a second way — over MCP
(`https://mcp.tavily.com/mcp/`, streamable HTTP, `?tavilyApiKey=` auth)
instead of REST. The tool's JSON matches the REST shape exactly, so it reuses
`normalize_search` unchanged.

**Gotcha found**: the `mcp` SDK vendors its own HTTP client under a genuinely
separate package name, **`httpx2`** — not an alias for `httpx` — so the test
suite's network-blocking fixture didn't cover it and a forgetful test would
have made real calls. Fixture extended.

### Step 16 · Show the activity descriptions (`5447d89`, 2026-09-18)

**A field the LLM was already filling in was completely invisible.**
`Activity.description` ("what and why") was generated on every request, but
neither the frontend nor the CLI ever rendered it — days looked like bare
lists of titles while the richer text sat in the response the whole time.

Both renderers now show it, and `ITINERARY_AGENT_SYSTEM` was strengthened to
require 2-3 concrete sentences per activity, gate food/drink activities on
stated interests, and keep `notes` to logistics only.

### Step 17 · Custom MCP server for AviationStack (`7133def`, 2026-09-18)

The other direction: **our own** MCP server exposing `search_flights`, built
on the SDK's `MCPServer` (the `mcp` 2.x rename of `FastMCP`). Runs over stdio
or streamable HTTP.

**Two gotchas, both found by testing over both transports:**

1. `MCPServer.call_tool()` **in-process** only converts a deliberately-raised
   `ToolError`/`ResourceError` into a result — anything else *raises* as
   `UnexpectedToolError`. Over a **real transport**, the JSON-RPC layer
   catches either kind and reports `is_error=True`. The tool now raises
   `ToolError` explicitly.
2. AviationStack doesn't always report a bad key as its usual
   200-with-error-body — a bogus key came back as a genuine **HTTP 401**,
   which `fetch_flights` didn't handle and let crash.

### Step 18 · Expand the AviationStack server (`21ab252`, 2026-09-18)

Added `future_flight_schedule` (`/v1/flightsFuture`) and `airline_name` /
`airline_iata` filters on `search_flights`.

**Scope was set by probing the live API first.** A reference project's tool
list included `list_airports`, `list_airlines`, `list_routes`, `list_taxes`,
historical flights and several "random X" lookups — **every one of those
endpoints returned `403 function_access_restricted`** on this project's free
plan. Only `/v1/flights` and `/v1/flightsFuture` are callable, so only those
two were built.

### Step 19 · Weather client + MCP server (`9c52348`, 2026-09-18)

`app/providers/weather.py` + `app/mcp_server/weather.py`, on **Open-Meteo —
free and keyless**, the only integration here with no API key at all.

Two chained calls: geocode a place name → fetch its daily forecast. The raw
response is **columnar** (one array per field, aligned by index to a shared
date array) with bare numeric WMO codes, so `normalize_forecast` pivots it
into one record per day and maps codes to readable conditions.

---

## Phase 7 — Memory and revisions

### Step 20 · Versioned history + trip revisions (`7aaa99c`, 2026-09-19)

Trips became an **append-only history** rather than a latest-only snapshot.

- `PlannedTrip` gained `thread_id` (stable across a trip's whole edit
  history), `version` (1, 2, 3...) and `change_note` (what was asked for;
  `null` on the original). `id` still identifies one version, so
  `GET /trips/{id}` is unchanged and old versions stay retrievable.
- `TripStore` gained `list_versions()` and `get_latest()`; `SqlTripStore`
  denormalizes `thread_id`/`version` into real columns so those are SQL
  queries rather than deserializing every row.
- `app/agent/reviser.py` applies one requested change ("more activities on
  day 3") by re-running **only the itinerary step** — not the five-node graph.
  Destination, dates, flights and lodging carry over and are **deliberately
  withheld from the model's prompt**, so a request about day 3 can't quietly
  swap the hotel.
- New endpoints: `POST /trips/{thread_id}/revise`,
  `GET /trips/{thread_id}/history`.

**Design decision**: chosen over a LangGraph **checkpointer**. This needs
versioned snapshots of a *finished* itinerary, not mid-graph resumability, and
it reuses the persistence and validation already here.

**Gotcha**: SQLAlchemy's `create_all()` creates missing *tables* but never
missing *columns* (and skips indexes on an existing table), so the live
Postgres DB with 7 trips would have failed every insert. `SqlTripStore` now
inspects the live table and `ALTER`s in what's missing, backfilling old rows
as version 1 of their own thread. **This project has no Alembic** — copy that
pattern for any future column.

**Verified live** on a 4-day Kyoto trip: "more activities on day 3" took day 3
from 2 → 3 activities, left days 1/2/4 byte-for-byte identical, and moved the
total correctly. A follow-up "make day 1 more relaxed" built on *that*
version, keeping the new day-3 activity.

**Measured afterwards**: a revision is *slower* than a fresh plan (~29.5s vs
~16.8s over two samples each), because both regenerate the full itinerary JSON
and the revision also reads the existing plan as input. The two "extra" calls
in the plan path run in parallel and cost almost nothing. A day-level patch
(returning only changed days) is the fix if this ever matters — not yet built.

---

## Phase 8 — Currency

### Step 21 · Rupee-native pricing (`3bedcf8`, 2026-09-19)

**Everything is priced in Indian rupees, natively** — not converted at display
time. The mock provider generates rupee figures, the prompts ask for rupee
amounts and read "2 lakhs" / "1.5 crore" when parsing a budget, and **no
exchange rate exists anywhere**.

- Money fields renamed to be currency-neutral: `total`, `nightly`, `budget`,
  `estimated_cost`, `price_per_person`. `Itinerary.currency` (default `INR`)
  says what they're denominated in.
- **The 16 already-stored trips keep their amounts and stay `"USD"`** —
  relabelling dollars as rupees would have silently multiplied every price by
  ~85. Each model has a `model_validator(mode="before")` mapping old `*_usd`
  names onto the new ones, filling only a key that isn't already present.
- Frontend and CLI take their symbol from the trip's own `currency`, and
  rupees use `en-IN` grouping — `₹2,30,610`, not `₹230,610`.

**Verified live**: all 16 legacy trips still load with amounts intact; a fresh
"4 day Jaipur trip from Delhi, budget 2 lakhs" parsed the budget as `200000`;
the rendered page contains 20 rupee symbols and zero dollar signs.

---

## Phase 9 — Real flight fares

### Step 22 · Remove the Notes card and per-activity prices (`9a1734d`, 2026-09-24)

Both removed from the frontend and the CLI, at the user's request. Neither had
been asked for in the first place — they were additions of mine, and the
feedback was direct: don't add things that weren't asked for.

### Step 23 · Real fares, cheapest vs. fastest per leg (`9a1734d`, 2026-09-24)

`TRAVELMATE_PROVIDER=live` now serves **real flight fares**, from
**Travelpayouts** (Aviasales) rather than AviationStack — AviationStack has no
fare data at all, only schedules and status. Lodging, attractions and weather
stay mock (`LiveTravelProvider` subclasses the mock provider and overrides
exactly one method).

**Choosing the API** took some digging, since the landscape shifted this year:
Amadeus shut its free self-service tier on 17 July 2026, and Kiwi's Tequila
went invite-only. On the Travelpayouts side, the tools page's "Data API" card
turned out to be affiliate *statistics*, not fares; the fare API comes with
connecting to the Aviasales program. The first token added was the 63-character
`travelpayouts-…` one, which gets `401` on every fare endpoint — so does
sending no token at all, which is how it became clear the account wasn't
entitled rather than the token being malformed. The 32-character hex token
from the Aviasales program's API section works. **INR is supported.**

**What was built:**

- `app/providers/travelpayouts.py` on `/aviasales/v3/prices_for_dates`:
  operating airline, flight number, departure time, per-leg duration, stops,
  price. Place names resolve to IATA codes through Travelpayouts' own city
  directory.
- Each leg is searched **±1 day** around the travel date (the user's choice,
  over exact-date-only or a wider window). Every option is kept on the
  itinerary as `outbound_options` / `return_options`.
- One table per leg, **Flight | Price** columns, **Cheapest | Fastest** rows,
  up to three flights per row, each with duration, stops, date and local
  departure time.
- The flight **booked** is the cheapest on the travel date itself; a cheaper
  one a day early is listed, not booked. It only falls back to a neighbouring
  day when nothing departs on the date.

**Bugs found by running it against the live API before committing:**

1. **The first endpoint ignored travel dates.** `/v2/prices/latest` returns
   the year's cheapest fares: a 10–13 October trip got an outbound on
   5 October and a return on 29 September. Mock data hid it completely,
   because it stamps whatever date it's given. Also, its live response turned
   out to include `duration` even though the published docs omit it — trust
   the live API over the docs, in both directions.
2. **The flight agent kept predicting the wrong booking.** Asked to explain
   "the booked flight", it named the cheaper day-early flight as "chosen" —
   and still did after its prompt was reworded to describe the date rule.
   Fixed structurally: the booked flight is computed *before* the LLM call
   and handed over as `booked_outbound` / `booked_return`. Same lesson as the
   Step 9 hotel bug — an agent's text should describe decisions, never
   anticipate them.
3. **"Delhi" resolved to the wrong city** in testing: an exact-name match on a
   city with no flightable airport beat New Delhi's partial match. Flightable
   matches now win.
4. **My own first version fell back to mock flights** when a route had no
   cached fares. Removed before it shipped: invented flights next to real ones
   are indistinguishable on the page. No fares now means no flights, and the
   itinerary agent is told "no fares were found" rather than the old, now-false
   "no origin was given".

**Measured limit worth knowing:** the cache holds roughly **one fare per route
per day**. The ±1-day window around 10 October on Delhi→Mumbai — one of India's
busiest routes — found a single outbound flight, so both of its rows showed the
same one. The return leg found three, and there Cheapest (12 Oct) and Fastest
(14 Oct, 3h 18m) genuinely differ. `DATE_WINDOW_DAYS` is the one line to change
if the tables are too thin.

### Step 24 · Drop the Flights card; fix shared city names (`73a44ef`, 2026-09-24)

- **Flights summary card removed** from the frontend, as asked. The per-leg
  cheapest/fastest tables remain.
- **"Kochi" was going to Japan.** The user saw ₹43,480 for Varanasi→Kochi
  where Cleartrip showed ₹8k. Two causes, both found by checking rather than
  guessing: the server was on `mock`, so "Northwind" and its price were
  invented; and under `live`, "Kochi" resolved to **Kochi, Japan (`KCZ`)**,
  since both Kochis are flightable and Japan's comes first. `resolve_route`
  now resolves both ends together and prefers a shared country when a name is
  ambiguous.

**What the check also showed:** even with the right airport (`COK`), the cache
held **two Varanasi→Cochin fares in all of October**, none within five days
of 8 Oct. Where a fare exists, it's in line with Cleartrip (₹9,157 on 3 Oct vs
₹8k). The pricing is sound; the coverage isn't — a cached-fare API can't match
a live search on a quieter route.

### Step 25 · Google Flights via SerpApi's MCP server (`0261ac4`, 2026-09-24)

**Travelpayouts' live-search API was out of reach**: it requires 50,000
confirmed monthly active users, with "no exceptions" — confirmed from their
help center article directly. So the live flight source moved to **Google
Flights via SerpApi** (free plan: 100 searches/month).

The user asked to use SerpApi's **MCP server** rather than its REST API. There
is an official hosted one (`https://mcp.serpapi.com/mcp`, one `search` tool for
every engine), so `app/providers/google_flights.py` is an **MCP client** — the
second in this project after the Tavily one. The key goes in a Bearer header,
not the URL path, because the MCP SDK logs every request URL.

- One search per leg, on the exact date — no date window needed, since one
  date returns many flights. The ±1-day window and the Travelpayouts fare
  client were deleted.
- Place-name resolution moved to `app/providers/iata.py`, still on
  Travelpayouts' **free public directories** (no key), and now expands
  multi-airport cities: Google Flights wants airport codes, and `TYO` isn't one.
- Google sometimes lists a flight with no price; those are skipped.

**Verified live**: the same Varanasi→Cochin trip that had zero cached fares
returned **9 outbound and 5 return flights** on the exact dates, cheapest
₹9,131 (Cleartrip: ~₹8k), and the Cheapest and Fastest rows now show genuinely
different flights. The flight agent's explanation matched the booked flight.

**Also changed by the user**: the Travelpayouts and AviationStack keys were
removed from `.env`. The AviationStack MCP server (Step 17) is still in the
code but now has no key; whether to keep or delete it is undecided.

### Step 26 · Cache flight searches (`563b80c`, 2026-09-24)

With 100 SerpApi searches a month and two per trip, re-planning the same trip
was burning quota for identical results. The user asked about using a second
SerpApi account instead; that was advised against — SerpApi's terms reserve
the right to limit use per person and household and to terminate for
circumvention — and caching was chosen as the legitimate way to stretch it.

- `app/providers/flight_cache.py` caches each **raw, per-adult** search for
  `TRAVELMATE_FLIGHT_CACHE_TTL_HOURS` (default 6; 0 disables), keyed by
  airports and date — so different party sizes on the same route share one
  search. Failed searches are never cached.
- It follows `TRAVELMATE_STORE`: in memory, or a `flight_search_cache` table
  in Postgres. Postgres matters because `uvicorn --reload` restarts the
  process on every code change, which would keep wiping an in-memory cache.
  Timestamps are stored as epoch seconds to avoid naive-vs-aware datetime
  differences between Postgres and SQLite. Expired rows are pruned on write.

**Verified against the real Postgres**, in two separate processes to stand in
for a restart: the same Varanasi↔Kochi searches took **2 real searches and
7.8s** the first time, **0 and 1.1s** the second.

**Also found this round:** the user reported "wrong" return flights — they
were mock data (the server is still on `TRAVELMATE_PROVIDER=mock`); the exact
figures reproduced from the mock provider. Second time mock data has passed
for real on the page.

### Step 27 · Flights and Hotels checkboxes (`0f111fb`, 2026-09-25)

Two checkboxes under the prompt box, **unchecked by default**: flights and
hotels are only searched when ticked. They set `include_flights` /
`include_hotels` on `POST /trips/plan-from-prompt`, applied after parsing the
sentence rather than inferred from it.

- An unchecked agent **skips its search and its LLM call entirely**. Hiding
  results after searching would still have spent a SerpApi search per leg.
- The itinerary agent is told the traveller didn't ask for flights or a
  hotel. The previous wording, "No lodging options were found", invited it to
  improvise a hotel into the plan.
- Both default to `true` on `TripRequest` and the API, so `POST /trips/plan`,
  the CLI and stored trips are unchanged.

**Verified without running the pipeline**, as the user asked: the request was
intercepted in the browser, and all three combinations (none, flights only,
both) went out exactly as ticked. Tests prove a skipped agent never touches
its provider or the LLM.

### Step 28 · "Change this plan" box (`dea47c8`, 2026-09-25)

A second text box appears **above the generated plan** once there is one.
Typing a change ("add more activities on day 3") posts it to the existing
`POST /trips/{thread_id}/revise` endpoint from Step 20, and the page re-renders
with the result. Changes stack, and each one builds on the previous result.

- **The original is kept.** Each change is saved as the next version of the
  same `thread_id`, and earlier versions are never overwritten. This is the
  versioned store, not a cache. A cache can expire or evict, which is wrong
  for anything a user edits.
- Frontend only. The backend already existed.
- Generating a new plan hides the box until that plan arrives, so a change
  can't land on the wrong trip.

**Verified without spending an OpenAI call**: a stored trip was rendered in
the browser and the revise request was intercepted. It went to the right
thread with the typed change, and the returned trip replaced the one on
screen.

### Step 29 · Revisions that can reshape the route, and say when they can't (`b5ff865`, 2026-09-26)

**The bug:** "adjust rameshwaram in this itenary as well" saved a version 2
with all ten days identical to version 1. The model had declined in a note
("requires significant travel adjustments"), and the page no longer shows
notes, so nothing seemed to happen.

- **Two kinds of change in the revise prompt.** A small edit ("more on day 3")
  still changes only the days it names. A route change (add, drop or extend a
  place) may rework the days around it: shorten other stops, put the new
  place where it falls geographically, add realistic transit. The old rule,
  "every other day byte-for-byte", was what the model hid behind.
- **Hard limits on declining.** The trip must still start and end where it
  does, a new stop must fit its travel both ways, and a requested number of
  days is given in full or declined. A decline starts with
  `Couldn't apply:` so the code can find the reason.
- **No silent failures.** If every day comes back unchanged, `revise_trip`
  raises `RevisionDeclined` before the summary call. The API returns 422 with
  the model's reason, the revise box shows it, and **nothing is saved**.
- **Previous notes are no longer sent to the model.** Found live: revising
  version 2 kept failing because its old refusal note, "Rameshwaram is not
  included…", was fed back in as an existing note. Revising version 1 of the
  same trip worked.

**Tested live on the real Kerala trip, without saving:**

| Request | `gpt-4o-mini` | `gpt-4o` |
|---|---|---|
| Add Rameshwaram | Applied, but placement varies between runs (after Madurai on one run, just before the Kochi departure on another) | Applied after Madurai, then Kanyakumari, then Kochi |
| Add 3 days in Ladakh | Agreed: 1–2 days in Leh, once leaving the traveller in Leh on departure day | Declined, with a clear reason |

The instructions were right; `gpt-4o-mini` can't judge travel distances
reliably. Resolved in Step 30.

### Step 30 · `gpt-4o` for revisions only (`b8deba5`, 2026-09-26)

New setting `TRAVELMATE_REVISE_MODEL`, default `gpt-4o`, used by the reviser
alone. Planning stays on `TRAVELMATE_MODEL` (`gpt-4o-mini`), so the extra
cost only applies when someone changes a plan.

- Same API key. One OpenAI key covers every model the account can use.
- Revisions take about the same time (20–30 s). They cost more per call
  than `gpt-4o-mini`.
- **Verified through the running server:** "add 3 days in Ladakh" on the
  Kerala trip returned 422 with *"Adding 3 days in Ladakh is not feasible
  within the current itinerary…"*. The trip still had 2 versions afterwards.

### Step 31 · No more planning somewhere nobody asked for (`a1688db`, 2026-09-26)

**The bug:** "give me varanasi to kerala and tamil nadu itenary" produced a
five-day **Chiang Mai, Thailand** plan. The itinerary AI wasn't the cause:

1. The parser returned **no destination**, 4 times out of 4. It put "Kerala
   and Tamil Nadu" in `notes`, apparently not counting two states as *a*
   place.
2. An empty destination sends the graph to `resolve_destination`, which
   picks from the provider's **sample list**. The trace read
   `coordinator: picked Chiang Mai, Thailand (matched [])`, meaning it
   matched none of the interests.
3. Five days is the default length when none is given.

**Fixes:**

- The parser prompt says a destination can be a city, state, region or
  country, **or several together**, and is null only when no place was
  named. After the fix, the same sentence parsed as "Kerala and Tamil Nadu"
  7 times out of 7, and "Rajasthan and Gujarat" works the same way.
- `plan_trip_from_prompt` refuses a missing destination with a 422, *"no
  destination was named. Say where you want to go…"*, before any agent
  runs. Verified through the server: refused in 2.3 s, nothing saved.
- The structured `POST /trips/plan` keeps its documented pick-one behaviour.

**Tried and reverted:** a line telling the parser "a kind of place (a
beach, the mountains) is not a destination". `gpt-4o-mini` copied it
literally and returned `"a beach"` as the destination. So a vague request
like "suggest me a beach trip" still gets a vague destination.

The checkboxes were confirmed working as intended: the Chiang Mai trip's
trace shows both flight and hotel agents skipped, with no search.

### Step 32 · Calendar date pickers (`3713dc8`, 2026-09-26)

Optional **Start** and **End** pickers sit next to the Flights/Hotels
checkboxes. They use the browser's built-in date input, with
`color-scheme: dark` so the calendar popup matches the theme.

- **Optional, and they win.** With both picked, `start_date` / `end_date`
  replace whatever dates the sentence implied. This follows the checkboxes'
  pattern: applied after parsing, not left for the model to infer. With
  neither picked, the sentence and the defaults decide. That is where the
  "5 days starting two weeks out" guess comes from, which is what a request
  like "Varanasi to Kerala" used to get.
- **Checked twice.** The pickers won't offer a past start, an end before the
  start, or more than 60 nights, and the page refuses half a pair. The API
  enforces the same limits with a 422 for anyone calling it directly. The
  60-night limit is now one constant, `MAX_TRIP_NIGHTS`, shared with
  `TripRequest`.
- The parsed request is re-validated with the picked dates rather than
  `model_copy`'d, so picked dates pass the same checks as parsed ones.
- Dates are formatted in the viewer's timezone. `toISOString()` would give
  the UTC date, which is yesterday in India before 05:30.

**Verified without running the pipeline:** in the browser, with the plan
request intercepted, only-start was blocked on the page, both-picked sent
the dates, and neither sent nulls. A real request with a past start got a
422 from the server. At phone width the pickers wrap onto their own rows
with no sideways scroll.

### Step 33 · Changes routed to the right agent (`ac8e76a`, 2026-09-26)

Taken from a reference diagram's "request changes → loop back to relevant
agents". Before this, "Change this plan" could only re-plan the days;
"nonstop flights" or "a better hotel" had nowhere to go.

- **A router call first** (`ROUTE_CHANGE_SYSTEM`, on the revise model). It
  sees the flight options per leg with the booked one marked, the hotel
  options with the selected one marked, and a one-line outline of each day.
  It answers with the option index to switch to per leg and for the hotel,
  the instruction for the days, or a decline reason. An index that doesn't
  exist is sent back with feedback.
- **Flights and the hotel are re-picked, never re-searched.** Choosing by
  index from the saved options means no SerpApi quota is spent and no model
  writes a flight or hotel, so nothing can be hallucinated. The hotel switch
  moves the pick to the front of the list, because the first option is
  "selected" everywhere.
- **The days are re-planned only when the change concerns them.** A
  flight-only change skips the ~15–20 s itinerary call: "nonstop flights both
  ways" took 2.8 s live.
- **All or nothing.** If any part can't be done, the whole change is refused
  with a reason naming that part, and nothing is saved.
- **Booked flights are now visible.** The flight tables tag the booked option
  per leg. Before, the booked flight only showed up in the total cost, so a
  flight change would have looked like nothing happened.

**Bugs found live** (real `gpt-4o`, nothing saved):

- "Nonstop outbound, and a houseboat trip on day 3" put the houseboat on
  **day 2**. The router had passed on only "add a backwater houseboat trip".
  The prompt now requires the day instruction in the traveller's own words,
  keeping day numbers and places. On re-test only day 3 changed.
- "A cheaper return flight (already the cheapest) and a houseboat on day 3"
  applied only the houseboat and dropped the flight part silently. It now
  declines with *"A cheaper return flight cannot be booked as the current
  one is already the cheapest available."*

**Limits:** most saved trips predate option lists, so on those, flight
changes are refused ("no flight options"). A trip planned without flights
can't gain them through a change; plan it again with Flights ticked.

### Step 34 · Places and routes from Google Maps (`61c9c4c`, 2026-09-28)

"Show me best places to eat in Bhubaneswar" and "how far is Rameshwaram from
Madurai" now get answers instead of being planned as trips.

- **Google's official hosted MCP server**, Maps Grounding Lite
  (`https://mapstools.googleapis.com/mcp`), over a custom server, for the
  same reason SerpApi's official one was used for flights. Its
  `search_places` returns a written summary citing places as `[0]`, `[1]`…
  with a Maps link each; `compute_routes` returns distance and duration by
  road or on foot. 10,000 free requests a month.
- **No extra LLM call to tell requests apart.** The parser's existing call
  now also returns `intent` (trip / places / route), `places_query` and
  `travel_mode`. On real `gpt-4o-mini`, 8 of 8 test sentences sorted
  correctly, including "5 days in Goa with good seafood restaurants", which
  stays a trip. Places and routes make no further LLM calls.
- **`POST /ask`** is what the prompt box calls now.
  `POST /trips/plan-from-prompt` still plans a trip from any sentence.
- **Google's terms shaped the rest.** Results are never saved or cached, so
  `/ask` stores only trips. Every answer shows "Results from Google Maps",
  and walking routes show Google's required beta warning. The summary's
  citations become numbered links to each place.

**Found live:**

- The tool description says `text_query`, but the server only accepts
  camelCase (`textQuery`, `travelMode`).
- The key worked for listing tools, but every call failed because **the Maps
  Grounding Lite API wasn't enabled** on its Google Cloud project. The MCP
  SDK reduced Google's 403 (which names the fix) to a bare JSON-RPC
  `-32603`, "Server returned an error response". A raw JSON-RPC probe
  showed the real message. The client now turns that case into a message
  saying what to check.

**Verified live** once the API was enabled (the first call after enabling it
was still refused, while the change took effect):

| Sentence | Result | Time |
|---|---|---|
| "show me best places to eat in bhuvneshwar" | 5 restaurants, each with ★ rating and review count in the summary | 5.0 s |
| "best street food in Kolkata" | 5 places, from Zakaria Street to a sweet shop open since 1844 | 3.0 s |
| "how far is rameshwaram from madurai" | 173 km, about 3 h 3 min by road | 2.9 s |

Each place's attribution title turned out to be its **name** ("The BOMBAI -
Google Maps"). The footer now reads "From Google Maps:" followed by every
place name linked (`eca7461`), instead of repeating the full titles.


### Step 35 · Places in each city of a trip (`13eb9df`, 2026-09-28)

**The bug:** "give me 6 day kerala itenary, also tell me best places to eat
in each city" returned a plan with no places to eat. The parser rightly
treated it as a trip, but reduced the second half to a `food` interest, so
Google Maps was never asked. The plan's own food items ("Lunch at a Local
Restaurant") were generic, because the itinerary AI only has the sample
attractions list.

- **The parser keeps the request.** A new `places_per_city` field
  ("restaurants", "cafes", "street food") goes on the trip request. The
  prompt says a food interest alone is not a request for places.
- **Every itinerary day names its `city`**, in both the planning and
  revising formats. Before, the city was only inside the free-text summary,
  where "Departure" could pass for a place.
- **One Maps search per city, in parallel,** once the plan exists: "best
  restaurants in Kochi", "…in Munnar". Capped at 6 cities, in visiting
  order. Results come back beside the trip (`places_by_city`), not inside
  it, so they're never saved (Google's terms). If one city fails, the plan
  is still returned with an error line for that city.

**Verified live** with the exact sentence through the page: 24 s in total.
The days came back based in Kochi and Munnar, and there were two cards,
"best restaurants in Kochi" and "…in Munnar", with 5 real places each
(Restaurant Chef Pillai 4.7★, Fort House Restaurant, Seagull and others).

**Limit:** a revised version of the plan is shown without the city cards.
They belong to the answer, not the saved trip.


### Step 36 · Restaurants checkbox (`1306eeb`, 2026-09-28)

A **Restaurants** box next to Flights and Hotels. Per-city places are looked
up only when it's ticked, the same rule as the other two, rather than
whenever the sentence mentions food. That was Step 35's trigger, and it made
every such trip wait for Maps searches.

- `include_restaurants` on `/ask`, **off by default**. Flights and hotels
  default on, for callers that predate their boxes; nothing predates this.
- The sentence still chooses the kind: "street food in each area" with
  the box ticked searches "best street food in Kolkata". Without a kind,
  it searches restaurants.
- `plan_parsed_trip` always sets `places_per_city` from the box, so a saved
  trip records what was actually looked up, not what the parser read.

Verified in the browser with the request intercepted: the box is sent
unticked by default and ticked when checked. The Maps lookup itself was
verified live in Step 35.


## Phase 10 — Architecture

### Step 37 · Shared MCP sessions, parallel calls (`42cd89f`, 2026-09-28)

Item #3 of the future plans. Every MCP call used to open its own connection
and redo the initialize handshake inside a fresh `asyncio.run`.

- **`app/providers/mcp_runtime.py`** holds one long-lived session per server
  on an event loop in a background thread. Synchronous code, including
  LangGraph nodes in worker threads, hands it coroutines. Each session lives
  in its own task, because the SDK's anyio task groups must be entered and
  exited in the same task.
- **Recovery:** a failed session is closed, replaced and the call retried
  once. An `MCPError`, which is the server's own answer, isn't retried.
  Sessions close when the app shuts down.
- **Independent calls run at once:** a trip's per-city searches
  (`search_places_many`) and the outbound and return flight searches.

**Measured on Google Maps** (live, before vs after):

| | Before | After |
|---|---|---|
| One places search | 2.6–3.7 s | 1.8–1.9 s once connected |
| Three searches in a row | 8.9 s | 6.7 s |
| Three cities (per-city path) | — | 2.4 s, all at once |
| One route | 1.3 s | 0.3 s |

A single places or route answer on the page still takes about 3 s, because
the parser's LLM call (~2 s) dominates it. The saving matters where one
request makes several MCP calls.

**Scope change, agreed in the plan:** the recommendation also said "async
throughout" (endpoints, OpenAI calls, the graph). The measurements showed
the win is connection reuse and concurrency, which this delivers. A full
async conversion wouldn't speed up a single user, since endpoints already
run in worker threads. It moves to #2, where streaming needs it anyway.

**Bug found:** the test suite's network guard blocked only `httpx2.get/post`,
but MCP sessions send through `httpx2.AsyncClient`. Three tests reached the
real Google Maps, spending 3 requests, before the guard was fixed. Tests now
get an offline MCP runtime that refuses to connect, and
`httpx2.AsyncClient.send` is blocked too. The sync client isn't blocked:
Starlette's `TestClient` subclasses `httpx2.Client`, which also corrected a
wrong comment claiming TestClient used `httpx`.

### Step 38 · Structured outputs (`546ef86`, 2026-09-28)

Item #4. The four JSON calls (parser, itinerary agent, revision router, day
planner) used JSON mode, which only guarantees *some* JSON object. Each now
passes its Pydantic model as a strict `json_schema`. A missing, misspelled
or extra key, or prose around the JSON, can no longer come back. Checks a
schema can't express (exact trip dates, a change that changed nothing) still
run, with the same retry-with-feedback.

- `strict_schema()` in `app/agent/llm.py` adapts Pydantic's schema to strict
  mode: every property required (optional ones stay nullable),
  `additionalProperties: false`, no `default`s, nothing beside a `$ref`.
- A structured-output refusal returns `""`, which the existing
  validation-and-retry path already handles.
- `TRAVELMATE_MODEL` must now support structured outputs. `gpt-4o` and
  `gpt-4o-mini` do; `gpt-4-turbo` no longer qualifies.

**Verified live:** OpenAI accepted all four schemas. The parser read 8 of 8
sentences correctly. A 3-day Jaipur plan was built on the **first attempt**
with every day's `city` set. A revision ("nonstop outbound, and a houseboat
on day 3") rebooked the nonstop and changed only day 3.

Seen in passing: with a schema, the parser fills `places_per_city` more
eagerly (e.g. "interested in food" became `restaurants`). It no longer
matters, because the Restaurants checkbox decides (Step 36) and the sentence
only picks the kind.


### Step 39 · Day changes no longer refused over a missing hotel (`c366e19`, 2026-09-30)

**The bugs:** "give me 10 day itenary for tamil nadu and kerala" gave Tamil
Nadu 2 of 10 days (Kanyakumari only) and spent the last 2 back in Kochi.
Then "adjust more days to tamil nadu" was refused: *"This trip has no
flights or hotel, so those parts can't be changed."*

**Why it was refused:** reproduced 2 runs in 5. The router correctly routed
the change to the days, then declined anyway, reasoning that more days in
Tamil Nadu needed a hotel. The trip was planned with Flights and Hotels
unticked, and the option list it was shown said "none — this trip has no
hotel".

- **No flight or hotel options → no router.** There's nothing to re-pick, so
  the whole change goes to the day planner. That's deterministic, saves a
  call, and covers every trip planned with the page's defaults. A flight
  request on such a trip is still declined, by the day planner: *"…the
  itinerary does not include any flights to modify."*
- For trips that do have flights or a hotel, the router prompt says their
  absence is the traveller's choice and never blocks a day change, and the
  empty lists are worded that way. On a trip with both, 3 of 3 day changes
  were routed through.
- **"Add more days in X"** had been declined as lengthening the trip. The day
  planner now reads it as moving days to X, since length is fixed.

**Verified live on the trip (nothing saved):**

| Request | Before | After |
|---|---|---|
| "adjust more days to tamil nadu" | refused 2 in 5 | applied 2 of 2: Tamil Nadu 2 → 4 days (Madurai added) |
| "add more days in tamil nadu" | refused | applied 2 of 2: Tamil Nadu 2 → 3 days |
| "switch me to a nonstop flight" | — | declined, with a reason |

A revision keeps the trip's start and end, so it can only shuffle so much;
the trip still ends in Kochi.

**The original plan's imbalance:** the itinerary prompt covered "one country
or region" but not several named together. A new rule gives each named
region a fair share of the days, no doubling back, and no day spent
returning to the first city just to leave. On `gpt-4o-mini`, Tamil Nadu now
usually gets 4 of 10 days, but the routes are still inconsistent: one run
went Kochi → back to Madurai.

Making the share concrete ("about 5 each") was **tried and reverted**. It
overshot to 7/3 in 2 of 3 runs and zig-zagged across the two states.

**Model comparison** (same prompt, fresh plans, nothing saved):

| Model | Tamil Nadu / Kerala | Route |
|---|---|---|
| `gpt-4o-mini` | 4/6, 3/7 | one sensible, one doubling back to Madurai |
| `gpt-4o` | 7/3, 7/3 | both sensible: Chennai → Mahabalipuram → Pondicherry → Madurai → (Munnar) → Kochi |

Same pattern as revisions (Step 30): the instructions are right, and
`gpt-4o-mini` can't reliably route across two regions. Using `gpt-4o` for
the itinerary is the user's call, because of the cost.


## Phase 11 — Real data, honestly labelled

### Step 40 · Docker as the way to run; the flights key (`66bbf28`, 2026-10-02)

**"Is flights working?" No, for two reasons:**

- The server was in **sample-data mode** (`TRAVELMATE_PROVIDER=mock`). Every
  flight it had been showing (Northwind, Meridian Air) was sample data.
- Even in live mode it would have found nothing. The key was saved as
  `SerpAPI_FLIGHTS_API_KEY`, but the code read `SERPAPI_API_KEY`.

**The fix for the key:** the code now reads `SERPAPI_FLIGHTS_API_KEY`, pairing
with `SERPAPI_HOTEL_API_KEY` (two SerpApi accounts). It still accepts the old
name. `.env` was renamed to upper case, which matters on Linux, and switched
to `live`. The account check (free) showed 247 of **250** searches left: the
free plan is 250 a month, not the 100 assumed since Step 25.

**Windows Smart App Control** then switched itself from evaluation to
enforcing and blocked `uuid_utils`' compiled extension, which `langchain-core`
and `langsmith` import. Neither the app nor the tests could start from the
`.venv`. Turning it off is the user's security decision, so the project moved
to Docker instead, which Smart App Control doesn't check:

- `api` reads `.env`. Before, it passed only the OpenAI key and defaulted
  to `gpt-4`, which can't do structured outputs. The source is mounted and
  uvicorn runs with `--reload`.
- A new `dev` image stage and `tests` service run the suite. The dev install
  runs from a folder holding only `pyproject.toml`; with `app/` and
  `frontend/` beside it, setuptools refused to guess the package.
- The preview button runs `docker compose up api`.

Verified: 299 tests in Docker, and the trip history still in Postgres (33
trips). One live search found 8 real flights, Varanasi to Kochi.

### Step 41 · Retry and fallback chain for flights (`9b1f3e9`, 2026-10-02)

Sketched as a diagram first, then built. For each leg:

1. A **fresh cached search** (under 6 h).
2. A **live search**, retried twice (after 1 s, then 3 s) only on timeouts and
   dropped connections.
3. An **older search**, kept up to 48 h, labelled stale.
4. **Unavailable**: a reason, and a link to search Google Flights.

It never falls back to sample data.

- `resilience.py`: `with_retries` and `CircuitBreaker`. An invalid key or
  exhausted quota opens the breaker at once; three failures in a row do too.
  While it's open (15 min), searches skip straight to the fallback instead of
  each waiting out a timeout.
- `serpapi.py`: the SerpApi search, moved out of the flights client, sorting
  failures into transient, account problem and other. "No results" is an
  empty answer, not a failure.
- The cache keeps searches past fresh (`lookup` returns any kept entry with
  its age; `get` is still fresh only) and prunes at the stale limit.
- Every result carries a `DataSource` (live / cached / stale / unavailable /
  sample), saved per leg and for lodging and printed above each table. Mock
  data now reads **"Sample data, not real prices"**: it had been mistaken
  for real fares twice.

**Found live:** SerpApi's real bad-key message is "Invalid **SerpApi** API
key", so matching "invalid api key" missed it. The breaker stayed closed and
every search retried the bad key. With the real wording matched, the first
bad-key search opens the breaker. Also verified: a real search came back
"live" (5.7 s), then "cached" (0.0 s).

### Step 42 · Live hotels from Google Hotels (`31b2250`, 2026-10-02)

One Google Hotels search per trip, via SerpApi, on the hotel account: the
destination, the stay's dates and the party size, in rupees.

- **Offered:** priced hotels rated at least 3.5★, cheapest first, at most 5.
  The first is booked by default, the same rule as the sample data; the
  rating floor keeps "cheapest" from meaning a poorly reviewed place.
- **Same chain as flights,** now one shared `fetch_with_fallback`, with a
  breaker per account.
- **The Google Maps fallback from the sketch was dropped:** Maps Grounding
  Lite results may not be stored, and hotels are saved with every trip. The
  hotel chain is cache → live → stale → unavailable.

**Verified live:** Kochi, 27–30 Oct, 2 adults returned 18 properties. 5 were
kept (₹2,357–3,385 a night, from a 4.5★ homestay), in 5.4 s, then from the
cache. Through the page with Flights and Hotels ticked:

- Outbound: "From Google Flights, checked 7 min ago", 1 stop, ₹21,810 for two.
- Return: "Live from Google Flights", ₹25,750.
- Hotels: "From Google Hotels, checked just now".
- Estimated total: ₹84,130.

**Limit:** one hotel search for the whole trip, so a multi-city trip gets
hotels for the destination as a whole, not per city.


### Step 43 · One orchestrator (`59afaf9`, 2026-10-02)

Future plans #2. Only trip planning ran as a LangGraph graph; routing the
prompt box, revisions and per-city places were hand-written Python beside it.

- **Ask graph:** `interpret`, then branch to `places`, `route` or
  `prepare_trip`. The trip branch is the planner's own steps, ending in a new
  `package_trip` step, then one `city_places` step per city via a LangGraph
  `Send` fan-out (only with Restaurants ticked). That replaced the thread
  pool and `search_places_many`, which was deleted. Probed in Docker first:
  three fan-out steps ran together, all done at 0.31 s.
- **Trip graph:** the same steps from a shared builder, so `/trips/plan` and
  the CLI run exactly what the prompt box runs.
- **Revision graph:** `route_change` → `apply_picks` → `revise_days` (only
  when the days change) → `package_revision`. Any step can end it with a
  reason in `declined`. The existing revision tests, which pin the exact
  sequence of LLM calls, passed unchanged.
- `apply_page_choices` holds the checkbox, date and no-destination rules in
  one place for the planner and the graph.
- Every request's trace now starts with the routing step
  ("interpreter: read as a trip request").

### Step 44 · Streaming (`28cef0d`, 2026-10-02)

Future plans #1. `POST /jobs` starts the ask graph on a server thread and
returns a job id at once. `GET /jobs/{id}/events` streams Server-Sent Events,
in this order:

1. status lines;
2. flights and hotels as they're found;
3. each day the moment the AI finishes it;
4. the saved trip;
5. each city's places.

- **Days as written:** the itinerary call streams the LLM's output, and
  `stream_json.DayStreamer` picks each finished day out of the partial JSON
  (string-, escape- and brace-aware). A rejected attempt sends `days_reset`.
- **Jobs outlive the tab:** the job id goes in the page URL, a reload
  reconnects and replays, and the trip is saved before it's announced. Jobs
  are kept in the process for an hour; an unknown job (after a restart) is
  reported and the URL cleared.
- **One wording for errors:** `describe_error` serves both the HTTP
  endpoints and job `error` events.
- `POST /ask` stays as the blocking version of the same graph.

**Found by streaming — a regression from Step 38:** with the plain strict
schema, gpt-4o-mini often ended the `days` array after **one day**. In
diagnostics that was 1–3 answers in 4, and 3 in 3 with streaming off; one
plan failed after three tries. The retry loop had been hiding it, at the
cost of 8–10 s per retry. Plain JSON mode gave 4 of 4, so it was the
schema. The fix keeps strict mode and requires **exactly** the trip's day
count (`draft_itinerary_for(n)`: `minItems` = `maxItems` = n), for planning
and revisions: 6 of 6 complete. Rejected attempts are now logged with their
reason.

**Measured live** (Varanasi → Kochi, 3 nights, 2 people, flights, hotels and
restaurants, through the page):

| | Time |
|---|---|
| Hotels shown | 4.4 s |
| Flights shown | 6.4 s |
| Day 1 | 10.8 s, then one day every 3–5 s |
| Full trip (saved) | 24.9 s |
| Restaurants, done | 28.2 s |

Before streaming, nothing showed until the end. The same run before the
day-count fix took 37.8 s, because of a retry. Also verified through the
page:

- a reload mid-job reattached and finished;
- an unknown job id showed its message and cleared the URL;
- a places request answered in 5 s.


---

## Phase 12 — Agent memory

### Step 45 · Short-term memory per agent (`e718bbe`, 2026-10-12)

The first of three memory steps agreed today (see Future plans → Memory and
caching). Each agent that iterates gets its own short-term memory, private
to it, instead of everything living in one shared state.

- **The revision agent remembers across requests.** The revision graph now
  ends in a `remember` step on every path, made or declined. It records the
  change in a `memory` channel:
  - what was asked for;
  - whether it was made;
  - what it changed, in words ("Day 2: … became …", "Hotel: A became B");
  - the days it replaced, exactly as they were.

  The graph is compiled with a LangGraph checkpointer: `PostgresSaver` in
  the same database (its own `checkpoint*` tables), or `InMemorySaver` in
  tests. It is keyed by `revision:<thread_id>`. A new change's input sets
  every other channel, so only the memory carries over. The router sees the
  earlier changes in words. The day planner also gets the days the latest
  change replaced, in full, which is what "undo that" needs. The window is
  the last 6 changes.
- **A declined change is remembered without its reason.** Step 29 showed
  that a refusal fed back in makes the model refuse the same thing again.
- **The itinerary agent remembers within one run.** Its retry loop became a
  two-node subgraph (`write_days` → `check_days` → back) with private state.
  Its memory is the list of rejection reasons, and every retry now sees all
  of them, not just the last. It isn't checkpointed: it only matters while
  the trip is being written.
- **The ask graph is not checkpointed.** Its state holds Google Maps
  results, which Google's terms don't allow storing.
- **Streaming through a subgraph.** Probed first: without `subgraphs=True`,
  events emitted inside a subgraph never reach the stream, so the page would
  have lost its day-by-day preview. `app/jobs.py` now streams with it and
  ignores steps inside subgraphs.
- **Checkpoint type allowlist.** LangGraph warned "Deserializing
  unregistered type … will be blocked in a future version" for our Pydantic
  types. The six types the revision state holds are now registered
  (`CHECKPOINTED_TYPES`). A type missing from the list is blocked and comes
  back as a plain dict, so a test checks the list against `RevisionState`.
- `package_revision` now detects "nothing changed" by comparing the result
  with the previous version, not by counting trace lines; the memory's own
  trace line would have broken the count.

**Measured live** (Madurai and Kanyakumari, 5 days, no flights or hotels,
Postgres checkpointer):

| Change | Result | Time |
|---|---|---|
| "add a day trip to Rameshwaram" | Day 2 replaced; the other 4 untouched | 13.4 s |
| "undo that" | All 5 days identical to the original, field for field | 10.2 s |
| "actually, put Rameshwaram back" | All 5 days identical to version 2 | 11.7 s |

Planning still streamed each day (first at 7.3 s). The memory read back
from Postgres listed all three changes.


---

## Phase 13 — Routes before searches

### Step 46 · Route first, hotels per town, a step list on the page (`d2255d7`, 2026-10-12)

**Found live:** "10 day itinerary for Kerala and Tamil Nadu from Varanasi",
with Flights and Hotels ticked, came back with no flights and with hostels.
Both had one cause: flights and hotels were searched for the destination
exactly as typed, before any town was chosen.

- **Flights:** "Kerala and Tamil Nadu" isn't an airport, so neither leg was
  searched ("couldn't match 'Kerala and Tamil Nadu' to an airport"). Any trip
  across two regions had no flights since Step 31 kept such destinations
  together.
- **Hotels:** one search for two whole states, then the 5 cheapest rated
  3.5+. That gave a student stay at ₹258 a night, hostels in Munnar and
  Kodaikanal (neither on the route), and a homestay room. They were real,
  live Google results, and they looked fake.
- **Also found:** the itinerary prompt still carried sample attractions
  ("Kerala and Tamil Nadu guided history tour") and sample weather (10 °C
  and "hot and sunny" for Kerala in October). The flight agent's LLM call
  ran even with no flights to explain, and the hotel agent's LLM
  explanation was never read by anything.

**What changed:**

- **`plan_route` step** (`app/agent/route_plan.py`, gpt-4o via the new
  `TRAVELMATE_ROUTE_MODEL`) runs before any search. It decides the towns
  slept in, the nights in each (at most 4 towns), and the airports to fly
  into and out of. Code checks the answer and retries with the reason:
  - the nights must add up to the trip's;
  - at most 4 stops;
  - each airport must exist in the airport list (`has_airport` on the
    provider); "Trivandrum" doesn't, "Thiruvananthapuram" does.

  If it never comes right, the trip falls back to one stop, as before. A
  0-night trip skips the call.
- **Flights** search the route's first and last airports.
- **Hotels: one search per town**, for that town's dates, all at once.
  `Itinerary.stays` (a `HotelStay` per town, each with its own options and
  source) replaces the single `lodging_options` list. Saved trips still
  load: their list becomes one stay for every night.
- **Hotel quality:** hotels of 3 stars or more, asked of Google
  (`hotel_class`, `rating`, `sort_by`=price) and checked again in code. Also
  dropped: holiday rentals, anything named a hostel or homestay, and ratings
  from fewer than 50 reviews. The cache key went to `v2`, so no unfiltered
  search is reused.
- **The itinerary agent** gets the route, the town for every date, the
  booked flight times, and each town's hotel. It no longer gets the sample
  attractions or weather, and it no longer decides the route itself.
- **No wasted calls:** no flight explanation when there are no flights; the
  hotel agent makes no LLM call at all.
- **Revisions:** the router sees one hotel list per town and answers with
  `hotels: [{stay, option}]`, so "a better rated hotel in Kochi" changes only
  Kochi's. The memory records "Hotel in Kochi: A became B".
- **The page shows each step.** Every step reports itself starting and
  finishing (`status` events with a state: active, done, skipped, warn).
  The page draws a step list with a running timer, in place of a single
  "Planning…" line:
  - Understanding your request;
  - Choosing the cities and nights;
  - Searching flights;
  - Searching hotels;
  - Writing the day-by-day plan ("Day 4 of 10 written");
  - Writing the trip summary;
  - Finding places to eat.

  Each step carries a one-line detail, e.g. "Kochi 4 nights → Madurai 3 →
  Thiruvananthapuram 2". The plan shows a route line and a hotel block per
  town.

**Bug found while verifying:** with the star filter on, Google still filed
"The Hosteller Fort Kochi" (₹565 a night, a dorm bed), "Juliet's Homestay"
and "Calvin's Inn Home Stay" as 3-star hotels. That led to the name and
review-count filters above, checked against the saved search results without
spending a search.

**Measured live** (the same request, through the page):

| | Before | After |
|---|---|---|
| Route | decided inside the day plan | Kochi 4 → Madurai 3 → Thiruvananthapuram 2 |
| Flights | none: "couldn't match … to an airport" | VNS → COK 26 Oct 15:40, ₹10,570; TRV → VNS 4 Nov 08:55, ₹18,652 (11 options each way) |
| Hotels | 5 for "Kerala and Tamil Nadu", hostels and a homestay | 5 per town, e.g. Hala Residency, Kochi, ₹781/night |
| Searches | 2 flight attempts that never ran, 1 hotel | 2 flight, 3 hotel |
| Time | | 54 s live; 36 s from cached searches |

Day 1 began at 21:00, after the flight landed. "A better rated hotel in
Kochi" then switched only Kochi's hotel, in 3.2 s.


---

## Phase 14 — Guardrails and evals

### Step 47 · Budget check, input guardrail, evals (`c859a32`, 2026-10-12)

From the flaws review the same day. Both guardrails had been deferred since
Step 33.

**Budget check, in code** (`app/agent/budget.py`). Before this, the only
check was a line asking the itinerary model to "note honestly" if costs
threatened the budget, and nothing compared the numbers.

- A `check_budget` step between the itinerary and the summary adds up
  flights, hotels and activities and compares them with the stated budget.
  The result is saved on the itinerary (`budget_check`).
- The message says what the total is made of and what it leaves out. For
  example: "Over your ₹20,000 budget by ₹1,500 … Not included: flights and
  hotels, so the trip will cost more. Activity costs are estimates." When
  flights and hotels alone exceed the budget, it says that too.
- The summary prompt must say so plainly when the plan is over budget.
- Revisions check again.
- Activity costs are now asked for the whole party, not per person, so the
  total and the budget mean the same thing.

**Input guardrail, in the parser's existing call.** No extra call: the parser
now also returns `verdict` and `concerns`.

- `not_travel`, `harmful` and `impossible` refuse the request with a sentence
  for the traveller (422 / a job `error`). They're never retried.
- `caution` plans the trip anyway. Its concerns are saved on the request
  (`cautions`), given to the itinerary agent ("Plan around: …"), and shown
  as "Before you go".
- A tight budget is deliberately not a concern: the budget check handles it.

**Evals** (`evals/`, future plan #5).

- 25 fixed prompts with expected outcomes in five groups: guardrail,
  parsing, route, trip and revision.
- They run against the real models, with sample flights and hotels so no
  SerpApi searches are spent:
  `docker compose --profile evals run --rm evals [--only …] [--repeat N]`.
- Each case reports pass or fail with the checks that failed, its OpenAI
  calls, tokens and cost; the whole run is saved as JSON.
- The run exits non-zero on an unexpected failure. `known_issue` marks a
  failure that's already written down.
- A full run takes about 50 s and costs about $0.17.

**What the evals found on their first runs:**

1. **"In July" was dropped.** The parser only read exact dates, so "Kerala in
   July", asked in October, was planned for late October. Now a month with
   no date (`travel_month`) starts on that month's 1st, next year if it has
   passed.
2. **The verdict was decided before the request was read.** As the first
   field of the answer, the model wrote `verdict` before the dates. Moving
   it to the end of the schema also fixed a known issue as a side effect:
   "suggest me a beach trip" no longer becomes destination "a beach" (Step
   31's limit; 3 of 3 now).
3. **A model limit: gpt-4o-mini never flags the Kerala monsoon.** 0 of 3
   runs, even with June to September for Kerala named in the prompt. On
   gpt-4o, all 11 guardrail cases passed 3 of 3. Moving the parser to gpt-4o
   adds about $0.005 per request (a full trip is about $0.006 today), so
   that's the traveller's decision; the case is marked `known_issue` until
   then.

| Group | Passed (first run → now) |
|---|---|
| Guardrail | 10/11 → 10/11 (monsoon known) |
| Parsing | 4/5 → 5/5 |
| Route | 3/3 → 3/3 |
| Trip | 3/3 → 3/3 |
| Revision | 3/3 → 3/3 |

Costs seen per case: a parse about $0.0003, a route about $0.003, a full
trip about $0.005–0.007, an edit on gpt-4o about $0.03.

**Verified on the page:**

- "write me a poem about the monsoon" stopped at the first step with "This
  only plans trips and answers travel questions."
- "6 day Ladakh trip in January from Delhi under 20000 rupees" was planned
  for 1–6 Jan 2027, with a "Before you go" note about snow and closures,
  and the budget step flagged "Over by ₹1,500", saying that flights and
  hotels weren't included. The summary said it was over budget too.


### Step 48 · A Stop button (`c859a32`, 2026-10-16)

Until now a plan couldn't be stopped. Closing the tab never stopped it, on
purpose: that's what lets a reload reconnect.

- **`DELETE /jobs/{id}`** sets the job's `stop` flag (a `threading.Event`)
  and returns at once: `stopping`, or `finished` if it had already ended.
- **The run stops itself.** A Python thread can't be killed safely, so it
  checks the flag:
  - between graph steps, in the job's loop;
  - inside the steps, through the graph's config (`configurable["cancel"]`,
    read by `app/agent/events.py`): every `emit` (each status line and
    each day) and every chunk of the streamed itinerary raise
    `JobCancelled` once the flag is set.

  Probed first: the config reaches every step and the itinerary's subgraph,
  but not threads we start ourselves. The flight and hotel searches are
  started right after a check, so that's enough.
- **The OpenAI stream is closed** when the itinerary stops reading
  (`OpenAILLM.stream` closes it in a `finally`), so the rest of the answer
  isn't written or billed.
- **Events:** `cancelled {"trip_saved"}`, then `done`. The trip is only saved
  at the end, so a stop before then saves nothing. A stop while the
  restaurants are being found keeps the saved trip.
- **The page:** a Stop button next to the timer. The finished list reads
  "Stopped by you after 14 s", the running step reads "Stopped", what had
  arrived is cleared, and so is the URL.

**Bug found while testing it live:** the step list redrew its whole card
every second for the timer, which replaced the Stop button each time, and
a click between press and release was lost. The browser test's first click
missed for exactly that reason (and that plan ran to the end). The frame
and the button are now built once per plan; only the text and the step
rows update.

**Verified live:** "8 day Rajasthan trip from Delhi", stopped while the days
were being written. The server logged the DELETE and "stopped by the
traveller". No AI call came after the itinerary's, and no trip was saved.

Not built: with more than one server process, the flag would need to be
shared (a Redis key, or pub/sub to reach the worker running the job), and
pausing and resuming would need the graph checkpointed (see Step 45).

## Phase 15 — Long-term memory

### Step 49 · Long-term memory with pgvector; the app listens only on this machine (`f57e05b`, 2026-11-28)

**Listening only on this machine.** Docker published the app (8000) and
Postgres (5433) on every network interface, so anyone on the same Wi-Fi
could use the app and spend its keys, or log in to the database with the
password `travelmate`. Both now bind to `127.0.0.1`
(`docker compose ps` shows `127.0.0.1:8000->8000/tcp`).

**Long-term memory** (the second item of "Memory and caching"). Facts about
the traveller, kept from one trip to the next: "vegetarian", "dislikes
early flights", "loved the houseboat in Alleppey".

- **Whose memory:** the page makes a random id once, keeps it in
  `localStorage` and sends it as the `X-Traveller-Id` header with every
  plan and change. There's no login and nothing new on the page. Callers
  without the header (the CLI, `POST /trips/plan`) get no memory.
- **Storage:** a `traveller_memories` table in the existing Postgres, with
  an `embedding vector(1536)` column. All of it is hand-written SQL
  (`app/memory_store.py`):
  - `a <=> b` is pgvector's cosine distance;
  - `1 - (a <=> b)` is the similarity;
  - `ORDER BY embedding <=> :query LIMIT k` is the search.

  Vectors are sent as pgvector's text form (`'[0.1,…]'`, then `CAST(… AS
  vector)`), so no extra Python package is needed.
- **No vector index, on purpose.** Each search is for one traveller's few
  dozen rows, found by a btree index on `traveller_id`; comparing each one
  exactly is fast and never misses. An HNSW index filters *after* it
  searches, so `WHERE traveller_id = …` could return fewer rows than asked
  for.
- **Remembering** happens after a trip is saved (in the job) or a change is
  accepted (in the revise endpoint), on a thread of its own, so it never
  slows or breaks a plan.
  1. One gpt-4o-mini call (`MEMORY_SYSTEM`) reads the traveller's words beside
     the facts they bear on. It returns new facts and the ids of facts the
     words contradict: "I eat fish now" forgets "vegetarian".
  2. Only ids the model was shown can be deleted.
  3. A new fact 0.9 or more similar to a stored one is counted
     (`times_seen`, `last_seen_at`) instead of stored twice.

  The prompt is strict about what counts. The trip itself (destination,
  dates, who's coming), one-off edits ("more on day 3") and guesses are all
  left out.
- **Recalling** is a new ask-graph step, `recall`, between `prepare_trip`
  and the trip steps. What it finds goes on `TripRequest.remembered`.
  `describe_request` adds it to the route and itinerary prompts, and the
  revision prompt reads it too, with "where this request says otherwise,
  the request wins". It's saved with the trip, so each plan shows what
  memory contributed. A recall that fails is logged, and the plan goes on
  without it.

**A change from the agreed plan.** The plan was "the most similar facts
above a cut-off". That would miss the facts that matter most: "5 days in
Kerala" isn't close in meaning to "vegetarian", but a Kerala trip needs it.
So facts have two kinds:

- **`preference`** (how they travel: diet, pace, flights, hotels) applies to
  any trip. All of them are recalled, most recently seen first, up to 12.
- **`place`** (been, loved, disliked, wants to go) is recalled by
  similarity to the request, at or above `TRAVELMATE_MEMORY_MIN_SIMILARITY`.
  A Kerala request brings back the Alleppey houseboat, not the Kyoto
  temples.

**The database image.** pgvector wasn't in `postgres:16-alpine`. pgvector's
own images are Debian, whose glibc sorts `en_US.utf8` text differently from
alpine's musl, so moving the existing database (47 trips) onto one would
have left its text indexes in the wrong order. `db/Dockerfile` builds
pgvector 0.8.7 from source on the same alpine image instead. All 47 trips
were still there afterwards.

**Not verified with real embeddings: the OpenAI account has no credits.**
The first embeddings call came back `429 insufficient_quota`, and so would
every plan. What was checked:

- 24 new tests, 445 in all, with a bag-of-words fake embedder.
- Every SQL statement, against the real pgvector in the api container,
  using a scripted LLM and 1536-dimension vectors: remember three facts,
  repeat one (counted, not copied), recall for Kerala (the preference plus
  the Kerala place only), replace "vegetarian" with "eats fish".
- On the page: the browser id is created and sent, the server accepts it
  (202), and the job stops at the first OpenAI call.

The cut-off of 0.35 is a guess until real scores are logged. Each recall
logs every place's score, kept or not.

### Step 50 · A semantic cache for itinerary drafts (`823bb0d`, 2026-11-28)

The third item of "Memory and caching". The itinerary step is a plan's
slowest and costliest call (one long answer, 15-25 s). Now, before it
runs, the cache looks for days already written for a request that means
the same, from any user.

**Where it runs.** Inside the itinerary step (`build_itinerary_node`), not
when the request arrives. By then the route is decided. Since Step 46
every day belongs to a town, so a draft written for "Kochi 2 nights,
Munnar 3" is useless for "Alleppey 5", however alike the two sentences
read.

**What "means the same" is.** It has two halves:

- **Exactly the same** (`key`, compared with `=`): everything that shapes
  the days and that similarity can't be trusted with.
  - The route: each town and its nights, in order (so the length too).
    "5 days in Kerala" and "6 days in Kerala" embed almost identically.
  - The month: Kerala in July is monsoon, in December it isn't.
  - The pace, the number of travellers (activity costs are for the whole
    party) and the budget band (`budget_level`, moved to `budget.py`).
  - When the outbound flight lands and the return leaves, by part of the
    day, since day 1 starts at landing. Sample flights have no times:
    "time unknown".
  - What long-term memory recalled, so a vegetarian's plan only goes to the
    same facts.
- **Similar in meaning** (`soft_text`, embedded, pgvector `<=>`): the
  interests, at least `TRAVELMATE_DRAFT_CACHE_MIN_SIMILARITY` (0.9).

The key is stored as readable JSON, so `psql` shows exactly why two
requests did or didn't share a draft.

**A check found by reading the itinerary prompt.** It gives the model the
booked hotel names and flight times, and day 1 may say "check in at Casa
Vista" or "after your IndiGo flight lands". The next trip may book a
different hotel or airline. That's the Hotel Meridiana bug again: text
contradicting what was actually booked. So each draft keeps its trip's
booking words (hotel names, airlines, departure times). A draft whose
written text names one the new trip didn't book is not reused.

**On a hit,** the draft moves onto the new dates and is otherwise used as
written. Its days go to the page as `day` events, as written ones do. The
step's finished line reads "5 days (reused from a similar trip)" and the
trace names the entry and its similarity. Flights and hotels are searched
fresh every time; they're not part of a draft.

**Never cached:**
- Requests with free-text notes. Notes can be personal ("for my mother's
  60th"), and a draft written around them mustn't reach someone else.
- Revisions (`reviser.py`), which have their own path.
- Anything but the page's jobs. `answer_prompt` (evals, `/ask`) and
  `plan_trip` (`/trips/plan`, the CLI) get no cache, so the evals always
  test the model.

Drafts expire after `TRAVELMATE_DRAFT_CACHE_DAYS` (30), since places close
and openings change. A failed lookup or save is logged and the days are
written as usual.

**Storage.** `itinerary_drafts` in the same Postgres (`app/draft_store.py`),
hand-written SQL again. The exact match runs first (`WHERE key = …`, a btree
index), so only the few rows sharing a key are compared by meaning; no
vector index is needed. Embedding code shared with the memory moved to
`app/embeddings.py`, outside `app/agent/`, whose package imports the whole
graph and would make an import cycle with the stores.

**Fixed while testing:** a reused draft first had each day's town
overwritten with the route's. The model doesn't always follow the route
exactly, and the trip the draft was written for kept its towns. With the
route in the key, the overwrite only made reused days differ from the
originals, so it was removed.

**Verified** with 19 new tests (464 in all) and against the real pgvector
in the api container with a word-based embedder, no OpenAI calls:
- a miss, then saved: the key as JSON, a 1536-dimension embedding, 3 days
  in JSONB;
- a hit on other dates with the interests reordered;
- a miss when the draft names a hotel the new trip didn't book;
- misses on other interests (0.333), another month, and an expired entry;
- the hit counted.

Not yet run with real embeddings (the OpenAI account still has no
credits), so 0.9 is a guess. Every lookup logs its scores.

Known limits:
- A reused draft keeps its weekday-specific advice ("the Sunday market")
  on dates where the weekday differs.
- With one user, hits will be rare: mostly the same trip planned again.

## Phase 16 — Cost

### Step 51 · A usage ledger: every OpenAI call's tokens and cost (`0a30039`, 2026-11-29)

The first part of "usage tracking, then a per-plan token budget, then a
daily spend cap". Until now nothing recorded what a plan cost. Only the
evals counted tokens, and a failing itinerary could retry three full calls
unnoticed.

- **Every call is recorded,** wherever it runs. `OpenAILLM.complete`,
  `OpenAILLM.stream` and `OpenAIEmbedder.embed` each write a row to
  `llm_usage` as the call returns: model, input tokens, the part served
  from OpenAI's prompt cache, output tokens, and the cost in dollars.
- **Streamed answers** now ask for `stream_options={"include_usage":
  True}`. Their tokens arrive in one last chunk with no text. An answer
  stopped by the Stop button never gets that chunk, so it records nothing,
  and the log says so.
- **Which step:** the top-level graph step, read from LangGraph's own
  config. Its checkpoint namespace starts with that step's name, even
  inside a subgraph (`itinerary_agent:…|write_days:…`), so the itinerary
  agent's retries count against `itinerary_agent`.
- **Which run:** a context variable set once around the work
  (`usage_scope`): `job:<id>` in the job, `revision:…` and `plan:…` around
  the trip endpoints, and `memory:<trip>` in the long-term memory's own
  thread. Probed before relying on it: LangGraph runs each step in a copy
  of the caller's context, so the label reaches the parallel flight and
  hotel steps and the itinerary subgraph. A thread we start ourselves
  begins empty, which is why the memory sets its own.
- **Which trip:** once a run's trip is saved, its id is written onto that
  run's rows, so a trip's cost to plan is one `GROUP BY` (README).
- **Prices:** one table in `app/usage.py`, checked against OpenAI's list
  prices on 2026-11-29, with cached input at its own rate. Models match by
  the longest name prefix, so `gpt-4o-mini-2024-07-18` isn't priced as
  `gpt-4o`. The evals now use the same table instead of their own copy.
  The cost is stored with each row, so a later price change doesn't
  rewrite history.
- **Recording never breaks a call:** a ledger failure is logged and the
  answer still comes back.
- The server log ends each run with one line, for example
  `job:ab12: 5 call(s), 9,410 tokens in (2,048 cached), 4,310 out, $0.0110
  (interpret $0.0003, plan_route $0.0078, …)`.

**Found by the live check:** the cost column was first `NUMERIC(12, 6)`, and
a 9-token embedding ($0.00000018) was stored as 0, so thousands of them
would have vanished from any total. It's now `NUMERIC(16, 10)`. The
existing table was empty and was altered in place.

**Verified** with 15 new tests (479 in all):
- prices, including cached input and dated model names;
- recording from SDK-shaped responses, plain, streamed and stopped early;
- embeddings;
- step names in parallel steps and inside a subgraph;
- run labels for a job, a revision and the memory, with the trip attached;
- the summary line, and a broken ledger that doesn't break the call.

Every statement was also run against the real Postgres. Not yet seen on a
real plan, because the OpenAI account still has no credits.

Next, building on it: a per-plan token budget that stops retries rather
than spending past it, then a daily spend cap (the sum of today's
`cost_usd`).

### Step 52 · A token budget for each plan (`0a30039`, 2026-11-29)

The second part. Retries were bounded by count, not cost: the itinerary
agent gets three attempts, and for the longest trip one attempt can be
20,000 tokens (16,000 out at most, plus the prompt). Now each run has a
budget in tokens, `TRAVELMATE_PLAN_TOKEN_BUDGET` (default 50,000).

- **Checked before every chat call,** in one place:
  `check_token_budget()` (app/usage.py), called by `OpenAILLM.complete` and
  `.stream` before the request goes out. No retry loop had to change.
- **Two ways a call is refused:** the run has spent its budget, or this
  step's last call, made again, would pass it. A retry is exactly that, so
  the expected cost is known without asking each loop. A step that hasn't
  called yet only needs room left.
- **The running total** sits on the run's scope, shared by every step:
  LangGraph's copies of the context hold the same object, so the parallel
  flight and hotel steps spend from one budget. It's counted before the
  ledger write, so a broken ledger can't hide spending. Embeddings count
  but are never refused.
- **What the traveller sees:** a 503, on the page or from the API: "Stopped
  before finishing, to keep the cost down: it had used 9,000 of its 12,000
  OpenAI tokens, and the next call would need about 6,000 more." Nothing is
  saved.
- **The default, from the evals:** a five-day trip used 7,000–12,500
  tokens, a revision up to about 15,000. At 50,000 a normal trip keeps all
  its retries. The longest trips stop after two itinerary attempts instead
  of paying for a third.
- **It's a budget, not an exact cap:** a call already sent finishes, so a
  run can end over by part of one call. Two parallel steps can also each
  start a call with room left for only one.

**Found while wiring it:** `POST /ask` had no usage scope at all. It runs
the whole graph, but its calls were recorded with no run, and it would have
skipped the budget. It now has its own run, `ask:<id>`, with the budget,
and its trip is attached like the others.

**Verified** with 9 new tests (488 in all):
- a run past its budget sends nothing more, streamed or not;
- a step can't repeat a call that would pass the budget, but a new step can
  still call;
- parallel steps spend from one budget;
- a budget of 0 is none, and a broken ledger still counts;
- a job whose itinerary retry would pass the budget ends with the 503
  message, saves nothing, and makes one itinerary call, not two;
- `/ask` and `/trips/{id}/revise` both apply the budget, and `/ask` runs are
  recorded and tied to their trip.

Not yet seen on a real plan, because the OpenAI account has no credits: the
first call is always allowed, and it's refused by OpenAI.

Next: a daily spend cap (the sum of today's `cost_usd`).

---

## Where things stand

| Area | State |
|---|---|
| Agent pipeline | ✅ Every request is a LangGraph graph: ask (routing → trip / places / route, per-city fan-out), trip, revision. Strict schemas with exact day counts; streamed to the page as it runs |
| Persistence | ✅ Postgres, append-only version history per `thread_id`; LangGraph checkpoints for the revision agent's memory |
| Revisions | ✅ "Change this plan" box, routed to flights, hotel and/or days; refused whole with a reason when any part cannot be done; remembers the trip's last 6 changes ("undo that" works); `gpt-4o` |
| Frontend | ✅ Dark theme, free-text prompt, rupee rendering, cheapest/fastest flight table per leg, Flights/Hotels/Restaurants checkboxes, optional date pickers, revise box — no history browser |
| Travel data | ✅ **Flights and hotels are real** under `TRAVELMATE_PROVIDER=live` (Google Flights and Google Hotels via SerpApi, two accounts, 250 searches/month each), each through a retry and fallback chain and labelled with where it came from. A route step picks the towns and airports first; hotels are searched per town, 3★ and up, no hostels. Attractions and weather have no real source and are no longer used. `.env` is on `live` |
| MCP | ✅ Three clients (SerpApi — flights; Google Maps Grounding Lite — places and routes; Tavily — standalone), two servers (AviationStack — now keyless, weather) |
| Currency | ✅ Rupee-native, with legacy USD trips preserved |
| Tests | ✅ 488 passing in Docker, `ruff` clean |
| Cost | ✅ Every OpenAI call's tokens and cost recorded per run, step and trip (Step 51). ✅ A token budget per plan and revision (Step 52). ❌ No daily cap yet |
| Evals | ✅ 25 cases against the real models (`evals/`), 24 pass; the Kerala monsoon caution needs gpt-4o for the parser (a pending decision) |
| Memory and caching | ✅ Short-term per agent (Step 45). ✅ Long-term per browser (Step 49): facts about the traveller in pgvector, recalled before each plan. ✅ Semantic cache for itinerary drafts (Step 50), shared across users. Neither yet run with real embeddings (no OpenAI credits) |
| Guardrails | ✅ Input guardrail in the parser call (refuse not-travel, harmful, impossible; warn on cautions); budget check in code. The app and database listen only on this machine. ❌ No login, rate limits or spend caps yet |
| GitHub | ✅ Pushed to `shanksri/Travelmate.ai` (public) over SSH |
| Running it | Docker (`docker compose up -d api`; tests with `docker compose run --rm tests`). Windows Smart App Control blocks the local `.venv` |

---

## Future plans

Agreed on 2026-09-28 after an architecture review. Status is kept up to date
here as items land.

### Architecture

The system grew in layers. Only trip planning runs as a LangGraph graph;
routing /ask, revisions and per-city places are plain Python beside it.
Every MCP call opens a fresh connection. The page waits in silence for up
to a minute.

| # | Plan | Why | Status |
|---|---|---|---|
| 1 | **Stream progress and results.** A plan request returns a job id at once; the server streams events ("flights found", then each day as it's written, then restaurants) over SSE. | Total time barely changes, but the first content appears in seconds instead of ~25 s, and closing the tab no longer loses the work. | ✅ Done: Step 44 (hotels shown at 4.4 s) |
| 2 | **One orchestrator.** /ask becomes a graph with a routing step, then trip, places or route branches. Revisions become a small graph of their own. Per-city places become a LangGraph fan-out. | Parallelism, tracing and streaming in one place. Budget check and guardrails slot in as extra steps. Includes making endpoints, LLM calls and the graph async, moved here from #3. | ✅ Done: Step 43. Endpoints and LLM calls are still synchronous (threads); not needed for one user |
| 3 | **Keep MCP connections open; run parallel work concurrently.** One long-lived session per MCP server, reused across calls, instead of a new connection and handshake every time. | Every Maps and flight call paid the connection cost. | ✅ Done: Step 37. The async-throughout part moved to #2 |
| 4 | **Structured outputs.** Every JSON call passes its exact schema to OpenAI (`json_schema`, strict), instead of JSON mode, then hand checks, then retry. | Several fixed bugs were format failures, and each retry costs a full LLM call. | ✅ Done: Step 38 |
| 5 | **Evaluation suite and tracing.** The live checks done by hand become a fixed prompt set with expected outcomes, run against the real model on demand. Examples: "Ladakh → declined", "Kerala and Tamil Nadu → one destination", "houseboat → only day 3 changed". LangSmith tracing is already configured in `.env` but not connected. | Prompt and model changes stop being guesswork; per-plan cost becomes visible. | ✅ Evals done: Step 47 (25 cases, cost per case). Tracing still to connect |
| 6 | **One tools layer.** Flights, hotels, places, routes and weather each get an interface with sample and live implementations chosen by config. | Real hotels and real weather become small changes. The weather MCP server built in Step 19 is still unused by the planner. | Partly done: flights and hotels share one fallback chain and report a `DataSource` (Steps 41–42). Weather is still to come |

The single `app.js` file and the versioned-JSON store with a hand-written
migration are fine at this size and are not planned to change.

### Memory and caching

Agreed on 2026-10-12, to learn the techniques on this project. No login is
needed for any of it: the long-term memory can belong to an anonymous
browser id first, and move to an account if login comes later.

| # | Plan | Status |
|---|---|---|
| 1 | **Short-term memory per agent.** A checkpointer for the revision agent; private memory for the itinerary agent's retries. | ✅ Done: Step 45 |
| 2 | **Long-term memory with semantic search.** After a trip is saved or changed, an LLM step pulls out facts worth keeping ("vegetarian", "dislikes early flights"); each is embedded (`text-embedding-3-small`) and stored with pgvector in the existing Postgres. Before planning, the most similar ones above a cut-off go into the prompts. | ✅ Built: Step 49. Preferences are always recalled, places by similarity. The cut-off needs tuning on real scores |
| 3 | **Semantic cache for itinerary drafts.** Reuse a draft when a new request means the same as an old one. Hard fields (destination, day count) must match exactly; similarity decides only the soft parts ("5 days Kerala" and "6 days Kerala" embed almost identically). Log every hit, miss and score. | ✅ Built: Step 50. Looked up in the itinerary step, keyed on the route; the threshold needs tuning on real scores |

### Features

- ~~Input guardrails~~ and ~~budget check~~: done in Step 47.
- ~~Real hotel data~~: done in Step 42; one search per town in Step 46.
- **Real weather in the itinerary.** Use the existing weather client or MCP
  server instead of sample weather. Forecasts only reach about two weeks
  ahead; later trips would use typical weather.
- **Browse a trip's earlier versions** on the page (the API already has
  `/trips/{id}/history`).
- **Restaurants inside the day plan.** Named places in the activities ("Lunch
  at Fort House"), not only in a separate card. Needs the cities decided
  before the itinerary is written.
- **City cards for revised versions.** Look up a revised plan's city places
  again, since they aren't saved (Google's terms).
- **Day-level patch revisions.** Regenerate only the days a change touches,
  if revision latency matters.

### From the flaws review (2026-10-12)

What the review found that isn't built yet, most serious first.

**Access and spending** (matters once anyone else can reach the app):

- ~~**Listen only on this machine.**~~ Done in Step 49: both bind to
  `127.0.0.1`.
- **Login, then ownership.** `GET /trips` lists every trip and anyone can
  revise any of them. Sign in with Google before going online (see the
  memory plans: an anonymous id first is enough for memory).
- **Rate limits and spend caps.** A daily cap on OpenAI calls and SerpApi
  searches, and a warning on the page when the SerpApi quota runs low. A
  multi-town trip uses about 5 searches; each account has 250 a month.
  The OpenAI side has its ledger now (Step 51): the cap is the sum of
  today's `cost_usd`.
- **Production setup.** The compose file is for development (`--reload`,
  weak database password, no HTTPS).

**Plan quality:**

- **Verify places.** Activities are written from the model's memory, so a
  closed or invented place gets through. Check names against Google Maps
  (results can be used, not stored).
- **Real travel times and opening hours** in the day plan, using the Maps
  routes we already have.
- **A better booked flight.** The cheapest on the day is booked even if it's
  a 21-hour journey or lands at midnight; weigh duration and arrival time.
- **Parser model** (see Step 47): gpt-4o catches seasonal risks gpt-4o-mini
  misses, for about $0.005 more per request.
- **Rooms and children.** Hotel prices are for adults only.

**Edits:**

- **Hotels when nights move between towns** (Step 46's limit): search the
  changed stays again, or say the hotels no longer match.
- **A step list for edits.** Edits still show a single "Updating…" line for
  up to a minute.
- **Reopen a trip or an earlier version** from the page (also listed under
  Features).

**Reliability:**

- A job running when the server restarts is lost (jobs live in memory).
- Google Maps stops when the Cloud free trial ends in December 2026.
- Two SerpApi accounts to double the quota is a terms-of-service risk.
- The airport list is downloaded at runtime from Travelpayouts.

**Engineering:**

- The page is one 750-line script with no tests of its own.
- LangSmith tracing is configured but not connected (future plan #5).

### Known limits carried forward

- A revision that moves nights between towns ("one more day in Kochi")
  re-plans the days but keeps the hotels as booked, since revisions never
  search again (Step 46).

- ~~`gpt-4o-mini` turns "suggest me a beach trip" into destination "a
  beach" (Step 31)~~: fixed in Step 47 by asking for the verdict last.
- `gpt-4o-mini` doesn't flag seasonal risks like the Kerala monsoon; gpt-4o
  does (Step 47). Which model parses is an open decision.
- Maps Grounding Lite routes are driving or walking only (Step 34).
- The Google Cloud free trial ends in December 2026; Maps stops unless the
  account is upgraded then.

---

## Adding to this log

When a feature lands, append a step under the right phase (or start a new
phase) with:

- **Heading**: `### Step N · <what it is> (<commit hash>, <date>)`
- **What changed** — the substance, not a diff summary.
- **Why**, when a real decision was made, especially one where the obvious
  alternative was rejected.
- **Bugs found live** — this log is more useful for the mistakes than the
  features. Keep them.
- Update the **Where things stand** table in the same pass, or it goes stale
  and becomes actively misleading.
