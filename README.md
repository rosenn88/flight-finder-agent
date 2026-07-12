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

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in what your chosen edition needs
python flight_finder_serverless.py
```

Python 3.12 was used for development. `.env.example` documents every
variable; `.env` itself is git-ignored and must never be committed.

Type a request at the prompt; `quit`, `exit`, or an empty line leaves.

## Calling the agent from another agent or orchestrator

`flight_finder_service.py` is the machine-facing entry point: **one JSON
request in (argv, `--file`, or stdin), one JSON result out on stdout**, exit
code 0/1, all progress noise on stderr — ideal for subprocess calls from an
orchestrator.

```bash
python flight_finder_service.py --pretty \
  '{"origin":"TLV","destination":"NYC","budget":900,"departure_date":"2026-09-10","return_date":"2026-09-24"}'

echo '{"request":"Tel Aviv to London on 2026-09-10, budget $300"}' \
  | python flight_finder_service.py
```

Request fields: `origin`, `destination` (city names or IATA codes),
optional `budget` (USD), `departure_date` / `return_date` (YYYY-MM-DD), or a
free-text `request` instead. **Structured input never touches the LLM** —
the search is deterministic and the Nebius endpoint is not started, so it
costs no GPU time. Only a free-text `request` goes through the LLM (with
auto-start); explicitly passed fields always win over what the LLM
extracted.

The result carries `query` (resolved IATA codes), `offers` (real cached
fares in USD, cheapest first, with booking links per market), `best_offer`,
`within_budget_count`, a one-line `summary`, and `llm_used`. On failure:
`{"ok": false, "error": "..."}` with exit code 1. When no live pricing is
available the offers are empty and `verify_links` carries manual-check URLs
— the agent never invents a price.

Both directions are validated with Pydantic — the `FlightRequest` /
`FlightResult` models in `flight_finder_service.py` are the service's
contract. Unknown request fields are rejected, so a typo'd field name fails
loudly instead of being silently ignored.

Python callers can skip the subprocess and
`from flight_finder_service import run; run({...})`.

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
above and import `nebius_endpoint_manager.py`, which handles everything —
including re-reading a changed URL/token from the cloud:

```python
import nebius_endpoint_manager as manager   # reads .env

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
flight_finder_local.py        shared agent logic + local-Ollama entry point
flight_finder_serverless.py   Nebius Serverless AI edition (recommended)
flight_finder_service.py      non-interactive JSON-in/JSON-out edition (for orchestrators)
nebius_endpoint_manager.py    endpoint lifecycle: auto-start, idle watchdog, URL refresh
nebius_serverless_deploy.sh   creates the serverless endpoint
endpoint_image/               Docker image: Ollama + model + in-cloud watchdog
  Dockerfile  entrypoint.sh  cloud_watchdog.sh  build_and_push.sh
flight_finder_nebius.py       Nebius VM edition (SSH tunnel)
nebius_vm_setup.sh            one-time Ollama setup for a Nebius VM
flight_finder_claude.py       Anthropic/Claude edition
flight_finder_agent.py        Nebius AI Studio edition
flight_agent_real*.py         earlier iterations (LangChain)
fake_nebius.py                test doubles: a stand-in Nebius CLI and a
fake_endpoint_server.py         mock endpoint, for lifecycle tests offline
.env.example                  documentation for every configuration variable
```

## Security notes

- `.env` (API keys, endpoint token) and `*.pem` keys are git-ignored — never
  commit them. The service-account private key reaches the container only at
  deploy time via `--inject-file`, not inside the image.
- Prefer `--auth` on the endpoint: without it, anyone who discovers the URL
  can use (and bill) it.
