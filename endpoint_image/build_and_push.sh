#!/usr/bin/env bash
# Build the endpoint image and push it to Nebius Container Registry, so it
# can be used as the "Image path" when creating the Serverless AI endpoint.
#
# One-time registry setup:
#   1. Console -> Container Registry -> create a registry, note its id.
#   2. nebius registry configure-helper     # docker auth for cr.*.nebius.cloud
#
# Usage:
#   NEBIUS_REGISTRY=cr.eu-north1.nebius.cloud/<registry-id> \
#     bash build_and_push.sh [model]
#
#   model   Ollama model to bake in (default: llama3.2:3b)
set -euo pipefail

MODEL="${1:-llama3.2:3b}"
: "${NEBIUS_REGISTRY:?Set NEBIUS_REGISTRY, e.g. cr.eu-north1.nebius.cloud/<registry-id>}"

# The path segment must be the registry id WITHOUT its "registry-" prefix
# (per the Container Registry quickstart), so strip it if present.
HOST="${NEBIUS_REGISTRY%%/*}"
RID="${NEBIUS_REGISTRY#*/}"
RID="${RID#registry-}"

TAG="$(echo "$MODEL" | tr ':/' '--')"
IMAGE="${HOST}/${RID}/flight-finder-llm:${TAG}"

docker build --build-arg MODEL="$MODEL" -t "$IMAGE" "$(cd "$(dirname "$0")" && pwd)"
docker push "$IMAGE"

echo
echo "✅ Pushed ${IMAGE}"
echo "   Use it as the endpoint's Image path (NEBIUS_IMAGE for the deploy script)."
