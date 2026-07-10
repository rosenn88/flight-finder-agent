"""Flight Finder Agent — Nebius Serverless AI edition.

The LLM runs as a Nebius SERVERLESS AI Endpoint: Nebius hosts the Ollama
container for you (no VM to manage), exposes it on a managed HTTPS URL, and
bills only while the endpoint is running. With endpoint authentication left
off, users call it with NO API key at all; optionally enable it and set
NEBIUS_ENDPOINT_TOKEN to keep strangers off your endpoint.

One-time deploy (console steps are in the script's header comment):
    NEBIUS_SUBNET_ID=vpcsubnet-... bash nebius_serverless_deploy.sh

Then in your local .env:
    NEBIUS_ENDPOINT_URL=https://<endpoint-id>.<region>.nebius.cloud
    NEBIUS_ENDPOINT_TOKEN=          # only if you deployed with --auth

All flight-search logic (city/IATA resolution, Travelpayouts pricing, the
agent loop) is reused from flight_finder_local.py — this file only redirects
the LLM traffic to the serverless endpoint.
"""

import os
import sys

# Emoji-safe stdout on consoles whose default encoding isn't UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import requests
from dotenv import load_dotenv

load_dotenv()

import nebius_endpoint_manager as manager

ENDPOINT_URL = os.environ.get("NEBIUS_ENDPOINT_URL", "").strip()
ENDPOINT_TOKEN = os.environ.get("NEBIUS_ENDPOINT_TOKEN", "").strip()
MODEL = (os.environ.get("NEBIUS_LLM_MODEL")
         or os.environ.get("OLLAMA_MODEL", "llama3.2:3b"))


def _add_lifecycle(base) -> None:
    """Auto-start before calls, auto-stop after idling (via the watchdog).

    Wraps base.ollama_chat so every LLM call first wakes the endpoint if
    needed, records activity, and keeps the idle watchdog alive.
    """
    orig_chat = base.ollama_chat

    def managed_chat(messages: list) -> dict:
        if not manager.ensure_running():
            raise requests.RequestException(
                f"endpoint {manager.ENDPOINT_ID} did not come up in time")
        # The manager may have discovered a fresh URL (it changes when the
        # endpoint is recreated) — keep the base module pointed at it.
        base.OLLAMA_HOST = manager.ENDPOINT_URL
        manager.record_call()
        manager.spawn_watchdog()
        return orig_chat(messages)

    base.ollama_chat = managed_chat

    if not manager.is_reachable():
        # Perhaps only our .env URL/token are stale (endpoint recreated).
        manager.refresh_from_cloud()
        base.OLLAMA_HOST = manager.ENDPOINT_URL
    if manager.is_reachable():
        # It's running (and billing) right now: opening the session counts
        # as activity, and the watchdog must exist to turn it off later.
        manager.record_call()
        manager.spawn_watchdog()
    else:
        # Don't boot it just to show the banner — the first request will.
        print("⏻ The endpoint is currently stopped; it will be started "
              "automatically on your first request.")
        base.check_ollama = lambda: None


def main() -> None:
    if not ENDPOINT_URL:
        print("❌ No serverless endpoint configured. Add to your .env:")
        print("     NEBIUS_ENDPOINT_URL=https://<endpoint>.nebius.cloud")
        print("     NEBIUS_ENDPOINT_TOKEN=   (only if auth is enabled on the endpoint)")
        print("   Deploy one first:  bash nebius_serverless_deploy.sh")
        sys.exit(1)

    auth_note = "endpoint token" if ENDPOINT_TOKEN else "no API key"
    lifecycle = (f"auto start/stop, {manager.IDLE_MINUTES:g} min idle limit"
                 if manager.ENDPOINT_ID else "manual start/stop")
    print(f"☁️  LLM server: {ENDPOINT_URL} (Nebius Serverless AI, "
          f"model {MODEL}, {auth_note}, {lifecycle})")

    # flight_finder_local reads these at import time, so set them first.
    os.environ["OLLAMA_HOST_URL"] = ENDPOINT_URL.rstrip("/")
    os.environ["OLLAMA_MODEL"] = MODEL
    if ENDPOINT_TOKEN:
        os.environ["OLLAMA_AUTH_TOKEN"] = ENDPOINT_TOKEN
    import flight_finder_local

    if manager.ENDPOINT_ID:
        _add_lifecycle(flight_finder_local)

    flight_finder_local.main()


if __name__ == "__main__":
    main()
