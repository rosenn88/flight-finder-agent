# Self-contained LLM endpoint image for Nebius Serverless AI.
#
# What it bundles:
#   * Ollama, serving on 0.0.0.0:11434 (the endpoint's configured port)
#   * the model itself, baked in at build time -> cold starts don't
#     re-download it, so auto-wake after an idle stop is much faster
#   * an in-cloud idle watchdog (cloud_watchdog.sh) that stops this very
#     endpoint after IDLE_MINUTES without LLM calls — no client machine
#     needs to stay online
#
# Build & push (see build_and_push.sh):
#   docker build --build-arg MODEL=llama3.2:3b -t <registry>/flight-finder-llm:llama3.2-3b .
FROM ollama/ollama:latest

ARG MODEL=llama3.2:3b
ENV MODEL=${MODEL}
ENV OLLAMA_HOST=0.0.0.0:11434

# jq: parse `nebius ... --format json`; curl: install the Nebius CLI the
# watchdog uses to stop its own endpoint.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates jq \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSL https://storage.eu-north1.nebius.cloud/cli/install.sh | bash \
    && ln -sf /root/.nebius/bin/nebius /usr/local/bin/nebius

# Bake the model into the image (starts a throwaway server just for the pull).
RUN ollama serve & sleep 8 && ollama pull ${MODEL}

COPY entrypoint.sh cloud_watchdog.sh /opt/llm/
RUN chmod +x /opt/llm/entrypoint.sh /opt/llm/cloud_watchdog.sh

EXPOSE 11434
ENTRYPOINT ["/opt/llm/entrypoint.sh"]
