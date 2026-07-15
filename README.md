# ✈️ Flight Finder Agent

An interactive, tool-calling LLM agent that finds flights from an origin to a
destination within a budget.

- **Cities or airport codes both work** — "Tel Aviv", "new york", `TLV`, `JFK`.
  City names are resolved to IATA codes with the free Travelpayouts
  autocomplete API, so the LLM never guesses a code.
- **Dates are optional** — without one the agent finds the cheapest upcoming
  date on the route; one-way and round trips are both supported.
- **Live prices** via the Travelpayouts (Aviasales) cached-fares API when
  `TRAVELPAYOUTS_TOKEN` is set; otherwise a built-in simulated pricing engine
  keeps everything runnable with zero accounts.
- **Deterministic parsing as ground truth** — budgets, dates, and locations
  are re-extracted from the user's text with plain code and override anything
  the LLM mis-reads.

Example session:

```
✈️  Your flight request: TLV to NYC on 2026-09-10, returning 2026-09-24, budget $900
```

## One brain, several LLM backends

All flight-search logic (location resolution, pricing, the agent/tool loop)
lives in `flight_finder_local.py`. The other entry points reuse it and only
change **where the LLM runs**:

| Entry point | LLM | Needs an API key? |
|---|---|---|
| `flight_finder_serverless.py` | **Nebius Serverless AI endpoint** (recommended — see below) | No key; optional endpoint token |
| `flight_finder_service.py` | none for structured input; the serverless endpoint for free text (**non-interactive** — JSON in, JSON out, for orchestrators) | Same as serverless |
| `flight_finder_local.py` | Ollama on your own machine | No |
| `flight_finder_nebius.py` | Ollama on a Nebius Console VM, reached over an auto-managed SSH tunnel | No |
| `flight_finder_claude.py` | Claude via the Anthropic SDK tool runner | `ANTHROPIC_API_KEY` or `ant auth login` |
| `flight_finder_agent.py` | Nebius AI Studio (OpenAI-compatible API) | `NEBIUS_API_KEY` |
| `flight_agent_real.py`, `flight_agent_real_claude.py` | earlier LangChain iterations, kept for reference | `NEBIUS_API_KEY` |

## Quick start

The agent is an installable package (`src/flight_finder/`, see
`pyproject.toml`):

```bash
pip install -e .            # the agent + its runtime deps
cp .env.example .env        # optional: fill in what your chosen edition needs
python flight_finder_serverless.py      # interactive chat (or: flight-finder-chat)
flight-finder '{"origin":"TLV","destination":"NYC","budget":900}'   # machine-facing
```

With **no configuration at all** everything still works, fully offline:
pricing falls back to a deterministic simulated engine and free-text parsing
to a regex heuristic — no keys, no network, no LLM. Responses always say
which mode produced them (`"pricing_source": "simulated"` vs
`"travelpayouts_cached_fares"`).

Python ≥3.10 (3.12 used for development). `.env.example` documents every
variable; `.env` itself is git-ignored and must never be committed.

Type a request at the prompt; `quit`, `exit`, or an empty line leaves.

## Calling the agent from another agent or orchestrator

The machine-facing entry point is **one synchronous callable** — a dict in,
a dict out, no HTTP server, no prompts:

```python
from flight_finder import run, Settings, FlightRequest, FlightResult

result = run({"origin": "TLV", "destination": "NYC", "budget": 900})
result = run({"request": "from Tel Aviv to London, budget $300"})
result = run({...}, Settings(pricing_backend="mock"))   # explicit injection
```

The same service is available as a CLI for subprocess callers — JSON on
stdout, progress on stderr, exit code 0/1:

```bash
flight-finder --pretty \
  '{"origin":"TLV","destination":"NYC","budget":900,"departure_date":"2026-09-10","return_date":"2026-09-24"}'
echo '{"request":"from Tel Aviv to London on 2026-09-10, budget $300"}' | flight-finder
```

### The contract (versioned — fields are never silently renamed)

**Request** (`flight_finder.FlightRequest`): `origin`, `destination` (city
names or IATA codes), optional `budget` (USD), `departure_date` /
`return_date` (`YYYY-MM-DD`), or a free-text `request` instead of the
fields. Unknown fields are rejected (`extra="forbid"`), so a typo'd field
name fails loudly instead of being silently ignored.

**Response** (`flight_finder.FlightResult`): `ok`, `query` (resolved IATA
codes + trip type), `offers` (USD, cheapest first, booking links per
market), `best_offer`, `within_budget_count`, `pricing_source`
(`"travelpayouts_cached_fares"` | `"simulated"` | `null`), a one-line
`summary`, and `llm_used`. When pricing is unavailable, `offers` is empty
and `verify_links` carries manual-check URLs — a price is never invented
silently. Errors: `BadRequest` is raised from `run()` (the CLI prints
`{"ok": false, "error": "..."}` and exits 1).

Both directions are validated with Pydantic v2 — the exported models ARE
the contract; construct `FlightRequest` on the caller's side to validate
before calling.

### Configuration is injected, never hardcoded

All config comes from env vars or a `flight_finder.Settings` object passed
to `run()` (see `src/flight_finder/config.py`): `TRAVELPAYOUTS_TOKEN`,
`NEBIUS_ENDPOINT_URL` / `_TOKEN` / `_ID`, `PRICING_BACKEND`
(`auto`/`travelpayouts`/`mock`/`none`) and `LLM_BACKEND`
(`auto`/`endpoint`/`ollama`/`heuristic`). `auto` uses whatever credentials
exist and degrades to the offline mode otherwise. **Structured input never
touches any LLM** — the Nebius endpoint is not started, so it costs no GPU
time; only a free-text `request` uses the configured extractor, and
explicitly passed fields always win over what it extracted.

### Tests

`pytest -m "not e2e"` runs the offline suite — no secrets, no network
(this is the submodule-bump gate). `pytest -m e2e` adds the live
Travelpayouts/autocomplete tests (skipped automatically when no token is
set).

---

## The Nebius Serverless AI endpoint

The recommended edition hosts the LLM (Ollama serving `qwen2.5:32b`, pulled
at start, plus `llama3.2:3b` baked into the image) as a
**Nebius Serverless AI endpoint**: Nebius runs the container, exposes it on a
managed HTTPS URL, and bills **only while the endpoint is running**. Callers
need no Nebius account and no API key — at most the endpoint's bearer token.

Cost control is fully automatic:

- **Auto-stop (in the cloud):** a watchdog baked into the container image
  (`endpoint_image/cloud_watchdog.sh`) stops the endpoint after a configurable
  idle window without LLM calls (`NEBIUS_IDLE_MINUTES` at deploy time,
  default 15 — this deployment uses **8 minutes**). Only real inference routes (`/api/chat`,
  `/api/generate`, `/api/embed`) count as activity — health checks and
  `/api/tags` probes don't keep it alive. It runs *inside* the endpoint, so
  the shutdown happens even when no client machine is online.
- **Auto-start (client side):** `nebius_endpoint_manager.py` probes the
  endpoint before every LLM call and, if it's stopped, starts it via the
  Nebius CLI and waits until it answers. The first response after a cold
  start takes a few minutes (the VM is reallocated); the model itself is
  baked into the image, so no re-download happens.

### Connecting from another agent

The endpoint speaks the **standard Ollama REST API** — anything that can call
Ollama can use it. Three things to know:

**1. Get the current URL and token.** They change every time the endpoint is
*recreated* (not on plain stop/start), so don't hardcode them — read them
live (endpoint name: `flight-finder-llm`):

```bash
# add --parent-id project-... if your CLI profile has no default project
ID=$(nebius ai endpoint get-by-name --name flight-finder-llm --format json | jq -r '.metadata.id')
nebius ai endpoint get --id "$ID" --format json \
  | jq -r '(.status.public_endpoints[] | select(startswith("https://"))), .spec.auth_token'
```

(Console path: AI → Serverless AI → Endpoints → the endpoint → Network →
Public endpoints, and Authentication for the token.)

**2. Call it like Ollama, with a bearer token:**

```bash
curl -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","messages":[{"role":"user","content":"hi"}],"stream":false}' \
  "$URL/api/chat"
```

```python
import requests
r = requests.post(f"{URL}/api/chat",
                  headers={"Authorization": f"Bearer {TOKEN}"},
                  json={"model": "llama3.2:3b", "stream": False,
                        "messages": [{"role": "user", "content": "hi"}]})
print(r.json()["message"]["content"])
```

`GET {URL}/api/tags` is a cheap liveness probe (and does not reset the idle
timer). A connection error usually just means the endpoint idled out — start
it and retry:

```bash
nebius ai endpoint start --id "$ID"     # then poll /api/tags until it answers
```

**3. Or reuse the lifecycle manager.** Python agents can skip all of the
above and import `flight_finder.endpoint_manager`, which handles everything
— including re-reading a changed URL/token from the cloud:

```python
from flight_finder import endpoint_manager as manager   # reads .env

manager.ensure_running()      # starts the endpoint if needed, waits until up
manager.record_call()         # call after each LLM request (idle bookkeeping)
manager.spawn_watchdog()      # optional local backup for the in-cloud watchdog
url, headers = manager.ENDPOINT_URL, manager._auth_headers()
```

It needs three `.env` entries (see `.env.example`): `NEBIUS_ENDPOINT_URL`,
`NEBIUS_ENDPOINT_ID`, and — only if the CLI isn't on `PATH`, e.g. running on
Windows with the CLI installed in WSL —
`NEBIUS_CLI=wsl -e /home/<user>/.nebius/bin/nebius`.
With the ID set, a stale URL/token heals itself automatically.

### Deploying (or recreating) the endpoint

One-time infrastructure: a Container Registry, a service account with the
editor role + an authorized key (keep the **private** key; the deploy script
rejects a public one), and a VPC subnet id.

```bash
# 1. Build the image (Ollama + baked-in model + in-cloud watchdog) and push it:
nebius registry configure-helper
NEBIUS_REGISTRY=cr.eu-north1.nebius.cloud/<registry-id> \
  bash endpoint_image/build_and_push.sh

# 2. Create the endpoint (--auth enables the bearer token; omit for keyless):
#    NEBIUS_EXTRA_MODEL runs a larger model than the baked-in one without
#    rebuilding the image — it's pulled at every endpoint start (set
#    NEBIUS_LLM_MODEL to it in .env so the client uses it).
NEBIUS_SUBNET_ID=vpcsubnet-... \
NEBIUS_EXTRA_MODEL=qwen2.5:32b \
NEBIUS_IDLE_MINUTES=8 \
NEBIUS_IMAGE=cr.eu-north1.nebius.cloud/<registry-id>/flight-finder-llm:llama3.2-3b \
NEBIUS_SA_ID=serviceaccount-... \
NEBIUS_SA_PUBLIC_KEY_ID=publickey-... \
NEBIUS_PROJECT_ID=project-... \
NEBIUS_SA_KEY_FILE=~/.ssh/private.pem \
  bash nebius_serverless_deploy.sh --auth

# 3. Put the printed endpoint id, URL, and token into .env.
```

Both scripts' header comments document every option, including the equivalent
web-console steps and how to run without the custom image or the watchdog.

## Repository layout

```
pyproject.toml                packaging: name, deps, console scripts
src/flight_finder/            THE installable package
  __init__.py                 public surface: run(), FlightRequest/FlightResult, Settings
  service.py                  the entry point: validated dict in -> validated dict out
  core.py                     shared agent logic (resolution, pricing, tool loop, local REPL)
  config.py                   Settings — every tunable, injectable, all-optional
  mock_provider.py            offline simulated pricing (the keyless default)
  serverless.py               Nebius Serverless AI interactive edition
  endpoint_manager.py         endpoint lifecycle: auto-start, idle watchdog, URL refresh
tests/                        offline suite (pytest -m "not e2e") + live e2e tests
flight_finder_local.py        ┐
flight_finder_serverless.py   ├ thin compatibility launchers for the package
flight_finder_service.py      ┘
nebius_serverless_deploy.sh   creates the serverless endpoint
endpoint_image/               Docker image: Ollama + model + in-cloud watchdog
  Dockerfile  entrypoint.sh  cloud_watchdog.sh  build_and_push.sh
flight_finder_nebius.py       Nebius VM edition (SSH tunnel)
nebius_vm_setup.sh            one-time Ollama setup for a Nebius VM
flight_finder_claude.py       Anthropic/Claude edition       (pip install -e .[editions])
flight_finder_agent.py        Nebius AI Studio edition       (pip install -e .[editions])
flight_agent_real*.py         earlier iterations (LangChain) (pip install -e .[editions])
.env.example                  documentation for every configuration variable
```

## Security notes

- `.env` (API keys, endpoint token) and `*.pem` keys are git-ignored — never
  commit them. The service-account private key reaches the container only at
  deploy time via `--inject-file`, not inside the image.
- Prefer `--auth` on the endpoint: without it, anyone who discovers the URL
  can use (and bill) it.
