"""Flight Finder Agent — the machine-facing entry point (for orchestrators).

One structured request in, one structured result out — no prompts, no REPL,
no server. Callers import it (``from flight_finder import run``) or use the
``flight-finder`` CLI, which reads JSON and prints JSON (stdout carries
nothing but the result; progress goes to stderr; exit 0 = ok, 1 = error).

Request:

    {
      "origin": "Tel Aviv",            city name or 3-letter IATA code
      "destination": "NYC",
      "budget": 900,                   optional, USD
      "departure_date": "2026-09-10",  optional, YYYY-MM-DD
      "return_date": "2026-09-24",     optional -> round trip
      "request": "free text..."        alternative to the fields above
    }

With origin and destination given, the search is fully deterministic and NO
LLM is involved. Only a free-text "request" needs extraction, and which
extractor runs is a config choice (see flight_finder.config.Settings):
the Nebius serverless endpoint, a plain Ollama server, or — the keyless
default — an offline regex heuristic. Explicitly passed fields always win
over what the extractor produced.

Pricing is likewise injected: live Travelpayouts fares when a token is
configured, otherwise a deterministic offline simulated engine (responses
say which via "pricing_source": "travelpayouts_cached_fares" | "simulated").
So with zero configuration the whole service runs offline and still returns
a fully-formed result — that's the CI / no-secrets mode.

Result: {"ok": true, "query": {...}, "offers": [...], "best_offer": {...},
"within_budget_count": n, "summary": "...", "llm_used": false}. Offers are
in USD, cheapest first, each with booking links. When pricing is
unavailable, "offers" is empty and "verify_links" carries manual-check URLs
instead — a price is never invented silently.

Both directions are validated with Pydantic: the request against
FlightRequest (unknown fields are rejected, so a typo'd field name fails
loudly instead of being silently ignored) and every response against
FlightResult before it is returned — the models ARE the service's contract.

Examples:
    flight-finder '{"origin":"TLV","destination":"NYC","budget":900}'
    echo '{"request":"from Tel Aviv to London on 2026-09-10, budget $300"}' \
        | flight-finder --pretty
    python -m flight_finder ...      # equivalent without the console script
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Literal, Optional

import requests
from pydantic import (BaseModel, ConfigDict, Field, ValidationError,
                      field_validator, model_validator)

from flight_finder import core as base
from flight_finder import mock_provider
from flight_finder.config import Settings

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PLACEHOLDERS = {"", "null", "none", "n/a"}


class BadRequest(ValueError):
    """Caller error — reported as {"ok": false, "error": ...}, exit code 1."""


# ----------------------------------------------------------------------
# The service contract: Pydantic models for the input and the output
# ----------------------------------------------------------------------
class FlightRequest(BaseModel):
    """What callers may send. extra='forbid' makes a typo'd field name
    (e.g. 'depart_date') a loud error instead of a silently ignored one."""
    model_config = ConfigDict(extra="forbid")

    origin: str = ""                       # city name or 3-letter IATA code
    destination: str = ""
    budget: Optional[float] = None         # USD; <= 0 counts as "no budget"
    departure_date: Optional[str] = None   # YYYY-MM-DD
    return_date: Optional[str] = None      # YYYY-MM-DD -> round trip
    request: str = ""                      # free text, used when the fields
                                           # above are absent

    @field_validator("origin", "destination", "request", mode="before")
    @classmethod
    def _text(cls, value):
        return "" if value is None else str(value).strip()

    @field_validator("departure_date", "return_date", mode="before")
    @classmethod
    def _date(cls, value):
        if value is None:
            return None
        value = str(value).strip()
        if value.lower() in _PLACEHOLDERS:
            return None
        if not _DATE_RE.match(value):
            raise ValueError(f"must be YYYY-MM-DD, got {value!r}")
        return value

    @field_validator("budget", mode="before")
    @classmethod
    def _budget(cls, value):
        if value is None or (isinstance(value, str)
                             and value.strip().lower() in _PLACEHOLDERS):
            return None
        try:
            budget = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"must be a number in USD, got {value!r}")
        return budget if budget > 0 else None

    @model_validator(mode="after")
    def _usable(self):
        if not ((self.origin and self.destination) or self.request):
            raise ValueError("provide 'origin' and 'destination', or a "
                             "free-text 'request'")
        if (self.departure_date and self.return_date
                and self.return_date < self.departure_date):
            raise ValueError("return_date is before departure_date")
        return self


class ResolvedPlace(BaseModel):
    input: str                             # what the caller wrote
    code: str = Field(pattern=r"^[A-Z]{3}$")
    name: str


class BookingLinks(BaseModel):
    google_flights: Optional[str] = None
    skyscanner: str


class Offer(BaseModel):
    price_usd: float = Field(ge=0)
    country: str
    market: str
    departure_at: Optional[str]
    return_at: Optional[str]
    within_budget: Optional[bool]          # None when no budget was given
    links: BookingLinks


class ResultQuery(BaseModel):
    origin: ResolvedPlace
    destination: ResolvedPlace
    departure_date: Optional[str]
    return_date: Optional[str]
    trip_type: Literal["one_way", "round_trip"]
    budget_usd: Optional[float]


class VerifyLink(BookingLinks):
    country: str


class FlightResult(BaseModel):
    """What the service returns on success — validated before every reply,
    so a malformed result is an internal error, never silent bad output."""
    ok: Literal[True] = True
    query: ResultQuery
    pricing_source: Optional[Literal["travelpayouts_cached_fares", "simulated"]]
    offers: list[Offer]
    best_offer: Optional[Offer]
    within_budget_count: Optional[int]     # None when no budget was given
    pricing_unavailable_reason: Optional[str] = None
    verify_links: Optional[list[VerifyLink]] = None
    summary: str
    llm_used: bool                         # True only when a real LLM ran


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _lenient_date(value):
    """For LLM-extracted dates: junk becomes None instead of an error."""
    if value is None:
        return None
    value = str(value).strip()
    return value if _DATE_RE.match(value) else None


def _lenient_budget(value):
    """For LLM-extracted budgets: junk becomes None instead of an error."""
    try:
        budget = float(value)
    except (TypeError, ValueError):
        return None
    return budget if budget > 0 else None


# ----------------------------------------------------------------------
# Free-text path: extract origin/destination/budget/dates
# ----------------------------------------------------------------------
# Terminators after the destination: the next clause of the sentence.
_ROUTE_END = (r"(?=\s+(?:on|for|by|between|departing|leaving|returning|"
              r"round|budget|under|within|in)\b|\s*(?:[,.;!?]|\$|"
              r"\d{4}-\d{2}-\d{2}|$))")
_FROM_TO = re.compile(rf"\bfrom\s+(?P<o>.+?)\s+to\s+(?P<d>.+?){_ROUTE_END}",
                      re.I)
_X_TO_Y = re.compile(rf"(?P<o>[A-Za-z][A-Za-z .'-]*?)\s+(?:to|->|→)\s+"
                     rf"(?P<d>.+?){_ROUTE_END}", re.I)
_ROUTE_NOISE = re.compile(r"^(?:flights?|fly|flying|trip|travel)\s+", re.I)


def _heuristic_extract(text: str) -> dict:
    """Keyless extractor: 'from X to Y' / 'X to Y' plus the deterministic
    date/budget parser. No LLM, no network — the offline default."""
    match = _FROM_TO.search(text) or _X_TO_Y.search(text)
    if not match:
        raise BadRequest("couldn't parse an origin and destination from "
                         "'request' (offline heuristic mode) — phrase it as "
                         "'from X to Y', or pass origin/destination fields "
                         "directly")
    parsed = base.parse_request(text)
    return {
        "origin": _ROUTE_NOISE.sub("", match.group("o").strip()),
        "destination": match.group("d").strip(),
        "budget": parsed["budget"],
        "departure_date": parsed["departure_date"],
        "return_date": parsed["return_date"] if parsed["wants_return"] else None,
    }


_lifecycle_added = False


def _llm_extract(text: str, settings: Settings) -> tuple:
    """Extracts the request fields from free text via the configured backend.
    Returns (fields dict, llm_used bool). Numbers and dates are re-read from
    the literal text (parse_request), overriding whatever the model copied."""
    backend = settings.resolved_llm_backend()
    if backend == "heuristic":
        return _heuristic_extract(text), False

    global _lifecycle_added
    if backend == "endpoint":
        url = settings.nebius_endpoint_url.strip().rstrip("/")
        if not url:
            raise BadRequest("llm_backend=endpoint but NEBIUS_ENDPOINT_URL "
                             "is not set")
        base.OLLAMA_HOST = url
        base.OLLAMA_MODEL = settings.nebius_llm_model or settings.ollama_model
        if settings.nebius_endpoint_token:
            os.environ["OLLAMA_AUTH_TOKEN"] = settings.nebius_endpoint_token
        if settings.nebius_endpoint_id and not _lifecycle_added:
            # Auto-start the endpoint before calls + idle bookkeeping.
            from flight_finder import endpoint_manager as manager
            from flight_finder import serverless
            manager.ENDPOINT_URL = url
            manager.ENDPOINT_ID = settings.nebius_endpoint_id
            serverless._add_lifecycle(base)
            _lifecycle_added = True
    else:  # "ollama"
        if not settings.ollama_host_url:
            raise BadRequest("llm_backend=ollama but OLLAMA_HOST_URL is not set")
        base.OLLAMA_HOST = settings.ollama_host_url.strip().rstrip("/")
        base.OLLAMA_MODEL = settings.ollama_model

    message = base.ollama_chat([
        {"role": "system", "content": base.SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ])
    calls = message.get("tool_calls") or []
    if not calls:
        raise BadRequest("the LLM did not extract a flight request from "
                         "'request' — rephrase it, or pass origin/destination "
                         "fields directly")
    args = calls[0].get("function", {}).get("arguments") or {}
    if isinstance(args, str):  # some models return JSON-encoded args
        try:
            args = json.loads(args)
        except ValueError:
            args = {}

    parsed = base.parse_request(text)
    return {
        "origin": str(args.get("origin") or "").strip(),
        "destination": str(args.get("destination") or "").strip(),
        "budget": parsed["budget"] if parsed["budget"] is not None
                  else _lenient_budget(args.get("budget")),
        "departure_date": parsed["departure_date"]
                          or _lenient_date(args.get("departure_date")),
        "return_date": (parsed["return_date"]
                        or _lenient_date(args.get("return_date")))
                       if parsed["wants_return"] else None,
    }, True


# ----------------------------------------------------------------------
# The deterministic search -> structured result
# ----------------------------------------------------------------------
def _offer_json(offer: dict, origin_code: str, dest_code: str, budget) -> dict:
    links = base.generate_flight_urls(origin_code, dest_code,
                                      offer["departure_at"] or "",
                                      offer["return_at"], offer["loc"])
    return {
        "price_usd": offer["price_usd"],
        "country": offer["loc"]["country"],
        "market": offer["loc"]["market"],
        "departure_at": offer["departure_at"],
        "return_at": offer["return_at"],
        "within_budget": (offer["price_usd"] <= budget) if budget is not None else None,
        "links": links,
    }


def search(origin: str, destination: str, budget,
           departure_date, return_date, settings: Settings) -> dict:
    origin_loc = base.resolve_location(origin)
    dest_loc = base.resolve_location(destination)
    problems = [f"origin {origin!r}"] if origin_loc is None else []
    if dest_loc is None:
        problems.append(f"destination {destination!r}")
    if problems:
        raise BadRequest(f"couldn't match {' or '.join(problems)} to any city "
                         "or airport — use a major city name or a 3-letter "
                         "IATA code")

    backend = settings.resolved_pricing_backend()
    if backend == "travelpayouts":
        offers = base.collect_market_offers(origin_loc["code"], dest_loc["code"],
                                            departure_date, return_date,
                                            token=settings.travelpayouts_token)
        source, fare_word = "travelpayouts_cached_fares", "real"
    elif backend == "mock":
        offers = mock_provider.collect_market_offers(
            origin_loc["code"], dest_loc["code"], departure_date, return_date)
        source, fare_word = "simulated", "simulated"
    else:  # "none"
        offers, source, fare_word = [], None, ""

    result = {
        "ok": True,
        "query": {
            "origin": {"input": origin, **origin_loc},
            "destination": {"input": destination, **dest_loc},
            "departure_date": departure_date,
            "return_date": return_date,
            "trip_type": "round_trip" if return_date else "one_way",
            "budget_usd": budget,
        },
        "pricing_source": None,
        "offers": [],
        "best_offer": None,
        "within_budget_count": None if budget is None else 0,
    }

    if offers:
        result["pricing_source"] = source
        result["offers"] = [_offer_json(o, origin_loc["code"], dest_loc["code"],
                                        budget) for o in offers]
        best = result["offers"][0]
        result["best_offer"] = best
        summary = (f"Cheapest {fare_word} fare ${best['price_usd']:,.2f} via "
                   f"the {best['country']} market")
        if not departure_date and best["departure_at"]:
            summary += f", departing {best['departure_at']}"
        if budget is not None:
            result["within_budget_count"] = sum(
                1 for o in result["offers"] if o["within_budget"])
            summary += (f" — within the ${budget:,.2f} budget."
                        if best["within_budget"] else
                        f" — ${best['price_usd'] - budget:,.2f} over the "
                        f"${budget:,.2f} budget.")
        else:
            summary += "."
        result["summary"] = summary
        return result

    # No data: say why and hand back manual-check links, never invent a price.
    if backend == "none":
        reason = "pricing disabled (pricing_backend=none)"
    elif backend == "travelpayouts" and not settings.travelpayouts_token:
        reason = "TRAVELPAYOUTS_TOKEN not set, live pricing disabled"
    else:
        reason = ("no cached fares for this route/dates — normal for dates "
                  "more than ~11 months out or unpopular routes")
    result["pricing_unavailable_reason"] = reason
    result["verify_links"] = []
    for loc in base.locales[:5]:
        if departure_date:
            links = base.generate_flight_urls(origin_loc["code"], dest_loc["code"],
                                              departure_date, return_date, loc)
        else:
            links = {"skyscanner":
                     f"https://www.skyscanner.{loc['sky_domain']}/transport/flights/"
                     f"{origin_loc['code'].lower()}/{dest_loc['code'].lower()}/"}
        result["verify_links"].append({"country": loc["country"], **links})
    result["summary"] = f"No live fares available ({reason}); use verify_links."
    return result


def run(req: dict, settings: Optional[Settings] = None) -> dict:
    """THE entry point: request dict in, result dict out (both validated).

    `settings` defaults to Settings() — i.e. environment variables, falling
    back to the fully-offline keyless mode. An invalid request raises
    BadRequest; network/LLM failures raise requests.RequestException.
    """
    if settings is None:
        settings = Settings()
    if not isinstance(req, dict):
        raise BadRequest("the request must be a JSON object")
    try:
        request = FlightRequest.model_validate(req)
    except ValidationError as exc:
        raise BadRequest(f"invalid request — {_validation_message(exc)}")

    origin, destination = request.origin, request.destination
    budget = request.budget
    departure_date, return_date = request.departure_date, request.return_date

    llm_used = False
    if not (origin and destination):
        extracted, llm_used = _llm_extract(request.request, settings)
        origin = origin or extracted["origin"]
        destination = destination or extracted["destination"]
        if budget is None:
            budget = _lenient_budget(extracted["budget"])
        departure_date = departure_date or _lenient_date(extracted["departure_date"])
        return_date = return_date or _lenient_date(extracted["return_date"])
        if not (origin and destination):
            raise BadRequest("couldn't determine both origin and destination "
                             "from 'request'")

    result = search(origin, destination, budget, departure_date, return_date,
                    settings)
    result["llm_used"] = llm_used
    return FlightResult.model_validate(result).model_dump()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Structured flight search: JSON request in, JSON result out.")
    parser.add_argument("json", nargs="?", help="the request as a JSON string")
    parser.add_argument("--file", help="read the request from a JSON file")
    parser.add_argument("--pretty", action="store_true",
                        help="indent the output JSON")
    ns = parser.parse_args(argv)

    # stdout must stay pure JSON: the reused modules print progress (endpoint
    # start dots, banners), so point everything they print at stderr and keep
    # a private handle for the one real output line.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    for stream in (real_stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    try:
        if ns.file:
            raw = Path(ns.file).read_text(encoding="utf-8")
        elif ns.json:
            raw = ns.json
        elif not sys.stdin.isatty():
            raw = sys.stdin.read()
        else:
            parser.error("pass the request as a JSON argument, --file, or on stdin")
        try:
            req = json.loads(raw)
        except ValueError as exc:
            raise BadRequest(f"invalid JSON: {exc}")
        result = run(req)
    except BadRequest as exc:
        result = {"ok": False, "error": str(exc)}
    except ValidationError as exc:  # our own reply is malformed — a bug here
        result = {"ok": False, "error": "internal error — the result failed "
                                        f"output validation: {_validation_message(exc)}"}
    except requests.RequestException as exc:
        result = {"ok": False, "error": f"LLM/endpoint request failed: {exc}"}
    except OSError as exc:  # unreadable --file etc.
        result = {"ok": False, "error": str(exc)}
    finally:
        sys.stdout = real_stdout

    print(json.dumps(result, indent=2 if ns.pretty else None), flush=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
