"""Lifecycle manager for the Nebius Serverless AI endpoint.

Adds two behaviors around flight_finder_serverless.py so the endpoint only
bills while it's actually being used:

  * auto-START — before an LLM call, if the endpoint is unreachable, run
    `nebius ai endpoint start` and poll until it answers.
  * auto-STOP — a small detached watchdog process (spawned automatically,
    survives the REPL closing) watches the timestamp of the last LLM call
    and runs `nebius ai endpoint stop` once NEBIUS_IDLE_MINUTES (default 15)
    pass without a call, then exits.

Requirements: the Nebius CLI installed and authenticated (`nebius init`),
and NEBIUS_ENDPOINT_ID in .env. Without an ID everything degrades
gracefully — calls go straight through and nothing is started or stopped.

Limitation: the watchdog runs on THIS machine. If it's off or asleep when
the idle window elapses, the endpoint stays up until the next client run.

Run `python -m flight_finder.endpoint_manager --watchdog` to start the
watchdog manually (the client normally does this for you).
"""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Walks up from this file, so both an editable install (repo .env) and a
# plain env-var deployment (no .env anywhere) behave sensibly.
load_dotenv()

_DIR = Path(__file__).resolve().parent

ENDPOINT_URL = os.environ.get("NEBIUS_ENDPOINT_URL", "").strip().rstrip("/")
ENDPOINT_ID = os.environ.get("NEBIUS_ENDPOINT_ID", "").strip()
IDLE_MINUTES = float(os.environ.get("NEBIUS_IDLE_MINUTES", "15"))
# The Nebius CLI command; may be a full path (use forward slashes on Windows).
_CLI = shlex.split(os.environ.get("NEBIUS_CLI", "nebius"))

# Cross-process state, next to this file so client and watchdog agree:
_LAST_CALL = _DIR / ".endpoint_last_call"        # unix ts of last LLM call
_HEARTBEAT = _DIR / ".endpoint_watchdog_alive"   # unix ts, proves watchdog runs
_LOG = _DIR / ".endpoint_watchdog.log"


def record_call() -> None:
    """Marks 'the LLM was used just now' for the idle watchdog."""
    try:
        _LAST_CALL.write_text(str(time.time()))
    except OSError:
        pass  # read-only filesystem (e.g. a cloud function) — the in-cloud
        #       watchdog still handles idle stops on its own


def _last_call() -> float:
    try:
        return float(_LAST_CALL.read_text().strip())
    except (OSError, ValueError):
        return 0.0


def _auth_headers() -> dict:
    token = (os.environ.get("NEBIUS_ENDPOINT_TOKEN")
             or os.environ.get("OLLAMA_AUTH_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def is_reachable(timeout: float = 4) -> bool:
    """True when the endpoint's Ollama answers — the source of truth for
    'running', so no CLI status parsing is needed."""
    if not ENDPOINT_URL:
        return False
    try:
        return requests.get(f"{ENDPOINT_URL}/api/tags",
                            headers=_auth_headers(), timeout=timeout).ok
    except requests.RequestException:
        return False


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run([*_CLI, *args], capture_output=True, text=True)
    except FileNotFoundError:
        return subprocess.CompletedProcess(
            [*_CLI, *args], 127, "",
            f"Nebius CLI '{_CLI[0]}' not found. Install it, or point "
            "NEBIUS_CLI in .env at it. Running on Windows with the CLI "
            "installed inside WSL, use:\n"
            "    NEBIUS_CLI=wsl -e /home/<user>/.nebius/bin/nebius\n")


def refresh_from_cloud() -> bool:
    """Re-reads the endpoint's current URL and auth token via the CLI.

    The tunnel hostname and token change when the endpoint is recreated, so
    a stale .env would otherwise make a running endpoint look stopped.
    Returns True if anything was updated (also mirrored into os.environ so
    flight_finder.core's call-time token lookup picks it up).
    """
    global ENDPOINT_URL
    if not ENDPOINT_ID:
        return False
    result = _run_cli("ai", "endpoint", "get", "--id", ENDPOINT_ID,
                      "--format", "json")
    if result.returncode != 0:
        return False
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return False
    changed = False
    for url in data.get("status", {}).get("public_endpoints") or []:
        if isinstance(url, str) and url.startswith("https://"):
            if url.rstrip("/") != ENDPOINT_URL:
                ENDPOINT_URL = url.rstrip("/")
                os.environ["NEBIUS_ENDPOINT_URL"] = ENDPOINT_URL
                changed = True
            break
    token = (data.get("spec", {}).get("auth_token") or "").strip()
    if token and token != os.environ.get("NEBIUS_ENDPOINT_TOKEN", "").strip():
        os.environ["NEBIUS_ENDPOINT_TOKEN"] = token
        os.environ["OLLAMA_AUTH_TOKEN"] = token
        changed = True
    return changed


def _model_ready() -> bool:
    """True when the model the client wants is present on the endpoint.

    Models pulled at runtime (NEBIUS_EXTRA_MODEL at deploy time) keep
    downloading for a few minutes after every cold start — calling them
    earlier would just fail. Without a configured model this is a no-op.
    """
    model = (os.environ.get("NEBIUS_LLM_MODEL")
             or os.environ.get("OLLAMA_MODEL") or "").strip()
    if not model:
        return True
    try:
        resp = requests.get(f"{ENDPOINT_URL}/api/tags",
                            headers=_auth_headers(), timeout=4)
        names = {m.get("name", "") for m in resp.json().get("models", [])} \
            if resp.ok else set()
    except (requests.RequestException, ValueError):
        return False
    return model in names or f"{model}:latest" in names


def ensure_running(max_wait: float = 900) -> bool:
    """Returns True once the endpoint answers AND has the wanted model.

    Starts the endpoint when it's down. A cold start reallocates the VM
    and re-downloads any runtime-pulled model, so allow several minutes.
    """
    if is_reachable():
        if _model_ready():
            return True
        print("⏳ Endpoint is up but the model is still downloading "
              "(happens after every cold start) — waiting...", flush=True)
    elif not ENDPOINT_ID:
        return False  # nothing we can do; the caller sees a connection error
    # Maybe it IS running and only our URL/token are stale.
    elif refresh_from_cloud() and is_reachable() and _model_ready():
        print(f"⏻ Endpoint URL had changed — now using {ENDPOINT_URL}",
              flush=True)
        return True
    elif not is_reachable():
        print(f"⏻ Endpoint is off — starting {ENDPOINT_ID} "
              "(the first response can take a few minutes)...", flush=True)
        result = _run_cli("ai", "endpoint", "start", "--id", ENDPOINT_ID)
        if result.returncode == 127:  # the CLI itself is missing
            sys.stderr.write(result.stderr)
            return False
        if result.returncode != 0:
            # 'already starting/started' is fine — the polling below decides.
            sys.stderr.write(result.stderr or "")

    deadline = time.time() + max_wait
    while time.time() < deadline:
        refresh_from_cloud()  # a restart can mint a fresh tunnel URL
        if is_reachable() and _model_ready():
            print("\n⏻ Endpoint is up.", flush=True)
            return True
        print(".", end="", flush=True)
        time.sleep(5)
    print(f"\n⏻ Gave up after {max_wait:.0f}s.", flush=True)
    return False


def stop_endpoint() -> subprocess.CompletedProcess:
    return _run_cli("ai", "endpoint", "stop", "--id", ENDPOINT_ID)


# ----------------------------------------------------------------------
# Idle watchdog
# ----------------------------------------------------------------------
def watchdog_alive() -> bool:
    try:
        return time.time() - float(_HEARTBEAT.read_text()) < 180
    except (OSError, ValueError):
        return False


def spawn_watchdog() -> None:
    """Launches the watchdog as a detached process, once.

    NEBIUS_IDLE_MINUTES=0 disables it — use that when the endpoint image
    carries the in-cloud watchdog (endpoint_image/cloud_watchdog.sh), which
    makes this local one redundant.
    """
    if not ENDPOINT_ID or IDLE_MINUTES <= 0 or watchdog_alive():
        return
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                   | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs["start_new_session"] = True
    try:
        with open(_LOG, "a") as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--watchdog"],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kwargs)
    except OSError:
        pass  # read-only filesystem — rely on the in-cloud watchdog


def _say(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_watchdog() -> None:
    """Stops the endpoint after IDLE_MINUTES without LLM calls, then exits."""
    if not _LAST_CALL.exists():
        record_call()  # no history: count idleness from now
    _say(f"watchdog up — will stop {ENDPOINT_ID} after "
         f"{IDLE_MINUTES:g} idle minutes")
    try:
        while True:
            _HEARTBEAT.write_text(str(time.time()))
            idle = time.time() - _last_call()
            if idle >= IDLE_MINUTES * 60:
                if is_reachable():
                    _say(f"idle {idle / 60:.1f} min — stopping endpoint")
                    result = stop_endpoint()
                    _say(f"stop exit code {result.returncode} "
                         f"{(result.stderr or result.stdout or '').strip()}")
                else:
                    _say("endpoint already unreachable — nothing to stop")
                return
            time.sleep(min(60.0, max(2.0, IDLE_MINUTES * 6)))
    finally:
        try:
            _HEARTBEAT.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    if "--watchdog" in sys.argv:
        run_watchdog()
    else:
        print(__doc__)
