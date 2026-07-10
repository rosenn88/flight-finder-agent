#!/bin/bash
# Container entrypoint: run Ollama (the endpoint service) and the in-cloud
# idle watchdog side by side. Ollama's log is tee'd to a file so the
# watchdog can see when LLM requests actually happen.
set -u

LOG="${OLLAMA_LOG:-/var/log/ollama.log}"
touch "$LOG"

ollama serve 2>&1 | tee -a "$LOG" &
/opt/llm/cloud_watchdog.sh &

# If either process dies, exit so the platform restarts the container.
wait -n
