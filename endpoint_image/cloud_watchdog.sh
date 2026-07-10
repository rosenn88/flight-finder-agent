#!/bin/bash
# In-cloud idle watchdog: stops THIS endpoint after IDLE_MINUTES without
# LLM calls, so the shutdown is guaranteed even when no client machine is
# online. Runs inside the endpoint container (started by entrypoint.sh).
#
# It watches Ollama's request log for real LLM traffic (/api/chat,
# /api/generate, /api/embed...) — load-balancer health checks against "/"
# don't count as activity.
#
# Required environment (set at endpoint creation, see nebius_serverless_deploy.sh):
#   NEBIUS_SA_ID                service account id (needs editor role)
#   NEBIUS_SA_PUBLIC_KEY_ID     the service account key's public id
#   NEBIUS_PROJECT_ID           parent project id
#   /secrets/sa_key.pem         the private key, injected with --inject-file
#                               (override the path with NEBIUS_SA_KEY_FILE)
# Plus ONE way to identify the endpoint to stop:
#   NEBIUS_ENDPOINT_ID          explicit id, or
#   NEBIUS_ENDPOINT_NAME        name to look up (default: flight-finder-llm)
# Optional:
#   IDLE_MINUTES                idle window before stopping (default: 15)
#
# If the credentials are missing, the watchdog disables itself and the
# container keeps serving normally.
set -u

IDLE_MINUTES="${IDLE_MINUTES:-15}"
LOG="${OLLAMA_LOG:-/var/log/ollama.log}"
KEY_FILE="${NEBIUS_SA_KEY_FILE:-/secrets/sa_key.pem}"
STAMP="$(mktemp /tmp/last_llm_call.XXXXXX)"

say() { echo "[watchdog $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

if [ -z "${NEBIUS_SA_ID:-}" ] || [ -z "${NEBIUS_SA_PUBLIC_KEY_ID:-}" ] \
   || [ -z "${NEBIUS_PROJECT_ID:-}" ] || [ ! -f "$KEY_FILE" ]; then
  say "service-account credentials not configured — idle auto-stop disabled"
  exec sleep infinity
fi

say "authenticating the Nebius CLI as $NEBIUS_SA_ID"
nebius profile create \
  --endpoint api.nebius.cloud \
  --service-account-id "$NEBIUS_SA_ID" \
  --public-key-id "$NEBIUS_SA_PUBLIC_KEY_ID" \
  --private-key-file "$KEY_FILE" \
  --parent-id "$NEBIUS_PROJECT_ID" \
  --profile watchdog || { say "CLI auth failed — idle auto-stop disabled"; exec sleep infinity; }

# The endpoint doesn't know its own id at creation time, so resolve it by
# name once the credentials work.
ENDPOINT_ID="${NEBIUS_ENDPOINT_ID:-}"
if [ -z "$ENDPOINT_ID" ]; then
  NAME="${NEBIUS_ENDPOINT_NAME:-flight-finder-llm}"
  ENDPOINT_ID="$(nebius ai endpoint list --profile watchdog --format json \
    | jq -r --arg n "$NAME" \
        '[.. | objects | select(.name? == $n) | (.id? // empty)] | first // empty')"
  if [ -z "$ENDPOINT_ID" ]; then
    say "could not resolve endpoint id for name '$NAME' — idle auto-stop disabled"
    exec sleep infinity
  fi
fi

# Refresh the activity stamp on every real LLM request line in the log.
( tail -F "$LOG" 2>/dev/null \
    | grep --line-buffered -E "/api/(chat|generate|embed)" \
    | while read -r _; do touch "$STAMP"; done ) &

IDLE_LIMIT="$(awk "BEGIN{print int($IDLE_MINUTES*60)}")"
INTERVAL=$(( IDLE_LIMIT / 3 )); [ "$INTERVAL" -lt 1 ] && INTERVAL=1; [ "$INTERVAL" -gt 30 ] && INTERVAL=30

say "armed — will stop endpoint $ENDPOINT_ID after $IDLE_MINUTES idle minutes"
while true; do
  sleep "$INTERVAL"
  idle=$(( $(date +%s) - $(stat -c %Y "$STAMP") ))
  if [ "$idle" -ge "$IDLE_LIMIT" ]; then
    say "idle ${idle}s — stopping endpoint $ENDPOINT_ID"
    nebius ai endpoint stop --id "$ENDPOINT_ID" --profile watchdog
    # A successful stop tears this container down; if we're still alive
    # after a while, the stop failed — wait and retry.
    sleep 120
  fi
done
