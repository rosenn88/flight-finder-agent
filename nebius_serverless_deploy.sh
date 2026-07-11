#!/usr/bin/env bash
# Deploy the flight-finder LLM as a Nebius SERVERLESS AI Endpoint.
#
# No VM to manage: Nebius runs the container for you, gives it a managed
# HTTPS URL, and bills only while the endpoint is running. With
# authentication left OFF (the default here), callers need NO API key.
#
# Two image options:
#   * Custom image (recommended): build it first with
#         NEBIUS_REGISTRY=cr.<region>.nebius.cloud/<registry-id> \
#           bash endpoint_image/build_and_push.sh
#     then pass it here via NEBIUS_IMAGE=... — the model is baked in (fast
#     cold starts) and the IN-CLOUD idle watchdog is included.
#   * Plain ollama/ollama (default when NEBIUS_IMAGE is unset): the model is
#     pulled at startup via an entrypoint override; no in-cloud watchdog
#     (the client-side one still works).
#
# The in-cloud watchdog stops the endpoint after NEBIUS_IDLE_MINUTES without
# LLM calls. To enable it, also set (see .env.example):
#   NEBIUS_SA_ID, NEBIUS_SA_PUBLIC_KEY_ID, NEBIUS_PROJECT_ID
#   NEBIUS_SA_KEY_FILE  (path to the service account's private key .pem)
#
# Requires the Nebius CLI, configured once:  https://docs.nebius.com/cli
#     nebius init
#
# Usage:
#     NEBIUS_SUBNET_ID=vpcsubnet-... [NEBIUS_IMAGE=cr...:tag] \
#       bash nebius_serverless_deploy.sh [model] [--auth]
#
#   model     Ollama model (default: llama3.2:3b); with NEBIUS_IMAGE the
#             model inside the image wins.
#   --auth    Enable endpoint token authentication. Nebius generates the
#             token — copy it into .env as NEBIUS_ENDPOINT_TOKEN. Without
#             --auth anyone who discovers the URL can use (and bill) your
#             endpoint, so prefer --auth beyond a short-lived demo.
#
# ── Prefer the web console instead? ─────────────────────────────────────
# Console -> AI -> Serverless AI -> Endpoints -> Create endpoint:
#   Image path:          your pushed image (or ollama/ollama:latest)
#   Ports:               11434
#   Entrypoint command:  (only for plain ollama/ollama)
#                        /bin/sh -c "ollama serve & sleep 5; ollama pull llama3.2:3b; wait"
#   Environment vars:    (only for the in-cloud watchdog) NEBIUS_SA_ID,
#                        NEBIUS_SA_PUBLIC_KEY_ID, NEBIUS_PROJECT_ID,
#                        NEBIUS_ENDPOINT_NAME=flight-finder-llm, IDLE_MINUTES=15
#   Files:               inject the SA private key at /secrets/sa_key.pem
#   Authentication:      off for keyless access, or on (save the token)
#   Computing resources: any preset; a small GPU makes llama3.2:3b snappy
#   Network:             Public Static IP
# Then copy the URL from the endpoint's Network -> Public endpoints field.
# ─────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODEL="llama3.2:3b"
AUTH=false
for arg in "$@"; do
  case "$arg" in
    --auth) AUTH=true ;;
    *) MODEL="$arg" ;;
  esac
done

: "${NEBIUS_SUBNET_ID:?Set NEBIUS_SUBNET_ID (Console -> VPC -> Subnets) first}"
NAME="${NEBIUS_ENDPOINT_NAME:-flight-finder-llm}"
IMAGE="${NEBIUS_IMAGE:-ollama/ollama:latest}"
# Pick these from the console's Computing resources step; the defaults below
# follow the platform/preset naming shown in the Nebius docs.
PLATFORM="${NEBIUS_PLATFORM:-gpu-l40s-a}"
PRESET="${NEBIUS_PRESET:-1gpu-8vcpu-32gb}"

EXTRA_ARGS=()
$AUTH && EXTRA_ARGS+=(--auth token)

# Keep the model loaded in VRAM for the endpoint's whole life — the idle
# watchdog stops the machine anyway, and re-loading a large model from disk
# after Ollama's default 5-minute unload is slow.
EXTRA_ARGS+=(--env "OLLAMA_KEEP_ALIVE=-1")

# Plain ollama image: pull the model at startup. Custom image: everything
# (model, entrypoint, watchdog) is already inside.
if [ -z "${NEBIUS_IMAGE:-}" ]; then
  EXTRA_ARGS+=(--container-command
    "/bin/sh -c 'ollama serve & sleep 5; ollama pull ${MODEL}; wait'")
elif [ -n "${NEBIUS_EXTRA_MODEL:-}" ]; then
  # Run a LARGER/different model than the one baked into the custom image,
  # WITHOUT rebuilding it: pull it in the background at every start (the
  # endpoint's disk is ephemeral, so this repeats after each idle-stop).
  # The watchdog and baked model keep working via the normal entrypoint.
  EXTRA_ARGS+=(--container-command
    "/bin/sh -c '(sleep 10; ollama pull ${NEBIUS_EXTRA_MODEL}) & exec /opt/llm/entrypoint.sh'")
  echo "==> Extra model ${NEBIUS_EXTRA_MODEL} will be pulled at every endpoint start."
fi

# In-cloud idle watchdog (only meaningful with the custom image).
if [ -n "${NEBIUS_SA_ID:-}" ]; then
  : "${NEBIUS_SA_PUBLIC_KEY_ID:?Set NEBIUS_SA_PUBLIC_KEY_ID for the watchdog}"
  : "${NEBIUS_PROJECT_ID:?Set NEBIUS_PROJECT_ID for the watchdog}"
  : "${NEBIUS_SA_KEY_FILE:?Set NEBIUS_SA_KEY_FILE (path to the SA private key .pem)}"
  if ! head -1 "$NEBIUS_SA_KEY_FILE" | grep -q "PRIVATE KEY"; then
    echo "❌ ${NEBIUS_SA_KEY_FILE} is not a PRIVATE key (the watchdog cannot" >&2
    echo "   authenticate with the public half — use the private key that was" >&2
    echo "   generated together with the authorized key)." >&2
    exit 1
  fi
  # --env is repeatable, strictly one KEY=VALUE per flag (a comma-joined
  # list ends up as ONE variable and the watchdog disables itself).
  EXTRA_ARGS+=(
    --env "NEBIUS_SA_ID=${NEBIUS_SA_ID}"
    --env "NEBIUS_SA_PUBLIC_KEY_ID=${NEBIUS_SA_PUBLIC_KEY_ID}"
    --env "NEBIUS_PROJECT_ID=${NEBIUS_PROJECT_ID}"
    --env "NEBIUS_ENDPOINT_NAME=${NAME}"
    --env "IDLE_MINUTES=${NEBIUS_IDLE_MINUTES:-15}"
    --inject-file "${NEBIUS_SA_KEY_FILE}:/secrets/sa_key.pem"
  )
  echo "==> In-cloud idle watchdog enabled (${NEBIUS_IDLE_MINUTES:-15} min)."
else
  echo "==> No NEBIUS_SA_ID set: in-cloud watchdog disabled (client-side one still works)."
fi

nebius ai endpoint create \
  --name "$NAME" \
  --image "$IMAGE" \
  --container-port 11434 \
  --subnet-id "$NEBIUS_SUBNET_ID" \
  --platform "$PLATFORM" \
  --preset "$PRESET" \
  "${EXTRA_ARGS[@]}" \
  --public

cat <<EOF

✅ Endpoint requested (ready in ~5 minutes). Next steps:
   1. Get its HTTPS URL:
        nebius ai endpoint get <endpoint_ID> --format json \\
          | jq -r '.status.public_endpoints[] | select(startswith("https://"))'
      (or Console -> the endpoint -> Network -> Public endpoints)
   2. In your local .env set:
        NEBIUS_ENDPOINT_URL=<that URL>
        NEBIUS_ENDPOINT_ID=<endpoint_ID>     # enables client auto-start
$($AUTH && echo '        NEBIUS_ENDPOINT_TOKEN=<the token printed above>')
   3. Run:  python flight_finder_serverless.py

💰 With the in-cloud watchdog the endpoint stops itself after idling; you
   can always pause it manually too:
        nebius ai endpoint stop --id <endpoint_ID>
EOF
