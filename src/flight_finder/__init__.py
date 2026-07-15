"""flight-finder: a flight-finding domain agent, importable as a git submodule.

The public entry point is :func:`run` — a structured dict in, a structured
dict out, synchronous, validated on both sides by the exported Pydantic
models (:class:`FlightRequest` / :class:`FlightResult`, the shared contract).
Configuration is injected via env vars or :class:`Settings`; with no
configuration at all the agent runs fully offline (simulated pricing,
heuristic free-text parsing — no keys, no network).

    from flight_finder import run
    run({"origin": "TLV", "destination": "NYC", "budget": 900})
"""

from flight_finder.config import Settings
from flight_finder.service import (
    BadRequest,
    BookingLinks,
    FlightRequest,
    FlightResult,
    Offer,
    ResolvedPlace,
    ResultQuery,
    VerifyLink,
    run,
)

__version__ = "1.0.0"
__all__ = [
    "BadRequest",
    "BookingLinks",
    "FlightRequest",
    "FlightResult",
    "Offer",
    "ResolvedPlace",
    "ResultQuery",
    "Settings",
    "VerifyLink",
    "run",
    "__version__",
]
