"""Flight Finder Agent — local model edition (Ollama).

Same flight-finding capabilities as the other agents (city names or IATA
codes, optional dates, budget, per-market live fares via Travelpayouts), but
the LLM runs entirely on YOUR machine via Ollama — no API key, no cloud LLM,
no per-token cost. Only the flight-data lookups (Travelpayouts) go online.

Setup:
    1. Install Ollama (https://ollama.com) and start it:  ollama serve
    2. Pull a tool-calling model (~2GB):                  ollama pull llama3.2:3b
    3. Run this script.

Override the model with OLLAMA_MODEL in .env (any Ollama model that supports
tool calling: llama3.2, llama3.1, qwen2.5, mistral-nemo, ...).
"""

import json
import os
import re
import sys
import urllib.parse
from typing import Optional

import requests
from dotenv import load_dotenv


def _utf8_stdout() -> None:
    """Emoji-safe stdout on consoles whose default encoding isn't UTF-8
    (e.g. Windows cp1252). Called from the CLI mains only — importing the
    package must not reconfigure the host process's streams."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

load_dotenv()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")


# ----------------------------------------------------------------------
# 1. Locale configuration
# ----------------------------------------------------------------------
# Each locale is a real point-of-sale: a Travelpayouts `market` code, the
# currency that market's booking sites display, the Google Flights region
# code (gl), and the Skyscanner domain suffix.
locales = [
    {"country": "US", "market": "us", "currency": "USD", "google_gl": "us", "sky_domain": "com"},
    {"country": "UK", "market": "gb", "currency": "GBP", "google_gl": "uk", "sky_domain": "net"},
    {"country": "IL", "market": "il", "currency": "ILS", "google_gl": "il", "sky_domain": "co.il"},
    {"country": "FR", "market": "fr", "currency": "EUR", "google_gl": "fr", "sky_domain": "fr"},
    {"country": "DE", "market": "de", "currency": "EUR", "google_gl": "de", "sky_domain": "de"},
    {"country": "ES", "market": "es", "currency": "EUR", "google_gl": "es", "sky_domain": "es"},
    {"country": "IT", "market": "it", "currency": "EUR", "google_gl": "it", "sky_domain": "it"},
    {"country": "CA", "market": "ca", "currency": "CAD", "google_gl": "ca", "sky_domain": "ca"},
    {"country": "AU", "market": "au", "currency": "AUD", "google_gl": "au", "sky_domain": "com.au"},
    {"country": "JP", "market": "jp", "currency": "JPY", "google_gl": "jp", "sky_domain": "co.jp"},
]

TRAVELPAYOUTS_HOST = os.environ.get("TRAVELPAYOUTS_HOST", "https://api.travelpayouts.com")
AUTOCOMPLETE_HOST = os.environ.get(
    "TRAVELPAYOUTS_AUTOCOMPLETE_HOST", "https://autocomplete.travelpayouts.com")


# ----------------------------------------------------------------------
# 2. Location resolution  (city name OR airport code -> IATA)
# ----------------------------------------------------------------------
# Offline fallback for common cities, used only if the autocomplete API is
# unreachable. The API is the primary path and needs no token.
_FALLBACK_CITIES = {
    "tel aviv": ("TLV", "Tel Aviv-Yafo"), "jerusalem": ("JRS", "Jerusalem"),
    "new york": ("NYC", "New York"), "london": ("LON", "London"),
    "paris": ("PAR", "Paris"), "tokyo": ("TYO", "Tokyo"),
    "rome": ("ROM", "Rome"), "madrid": ("MAD", "Madrid"),
    "berlin": ("BER", "Berlin"), "washington": ("WAS", "Washington"),
    "los angeles": ("LAX", "Los Angeles"), "sydney": ("SYD", "Sydney"),
    "toronto": ("YTO", "Toronto"), "amsterdam": ("AMS", "Amsterdam"),
    "barcelona": ("BCN", "Barcelona"), "bangkok": ("BKK", "Bangkok"),
    "dubai": ("DXB", "Dubai"), "athens": ("ATH", "Athens"),
}

_resolve_cache: dict = {}


def resolve_location(text: str) -> Optional[dict]:
    """Resolves user input (IATA code or city name) to {'code', 'name'}.

    Returns None when nothing matches, so the caller can ask the user to
    rephrase instead of searching a wrong route.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    key = raw.lower()
    if key in _resolve_cache:
        return _resolve_cache[key]

    # Already an IATA code? (exactly 3 letters, e.g. TLV / jfk)
    if re.fullmatch(r"[A-Za-z]{3}", raw):
        result = {"code": raw.upper(), "name": raw.upper()}
        _resolve_cache[key] = result
        return result

    # Primary: Travelpayouts autocomplete (no token required). City codes
    # like NYC/LON cover all of a city's airports in the pricing API.
    try:
        resp = requests.get(
            f"{AUTOCOMPLETE_HOST}/places2",
            params={"term": raw, "locale": "en", "types[]": ["city", "airport"]},
            timeout=10,
        )
        resp.raise_for_status()
        places = resp.json()
        place = next((p for p in places if p.get("type") == "city"), None) or \
            (places[0] if places else None)
        if place and place.get("code"):
            result = {"code": place["code"], "name": place.get("name", raw)}
            _resolve_cache[key] = result
            return result
    except (requests.RequestException, ValueError):
        pass  # fall through to the offline map

    if key in _FALLBACK_CITIES:
        code, name = _FALLBACK_CITIES[key]
        result = {"code": code, "name": name}
        _resolve_cache[key] = result
        return result

    _resolve_cache[key] = None
    return None


# ----------------------------------------------------------------------
# 3. Deterministic request parser  (ground truth for numbers)
# ----------------------------------------------------------------------
# Small local models are unreliable at copying numbers, so dates and the
# budget are re-read from the user's literal text and treated as
# authoritative, overriding whatever the model extracted.
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_RETURN_WORDS = re.compile(r"\b(return|returning|round[\s-]?trip|coming back)\b", re.I)


def parse_request(text: str) -> dict:
    """Extracts dates and budget directly from the user's literal text."""
    text = text or ""
    dates = _DATE_RE.findall(text)
    wants_return = bool(_RETURN_WORDS.search(text)) or len(dates) >= 2

    budget = None
    bm = (re.search(r"budget[^\d]{0,15}([0-9][0-9,]*)", text, re.I)
          or re.search(r"\$\s*([0-9][0-9,]*)", text)
          or re.search(r"([0-9][0-9,]*)\s*(?:usd|dollars)\b", text, re.I))
    if bm:
        budget = float(bm.group(1).replace(",", ""))

    return {
        "departure_date": dates[0] if dates else None,
        "return_date": dates[1] if (wants_return and len(dates) >= 2) else None,
        "budget": budget,
        "wants_return": wants_return,
    }


# Set by main() before each agent call so the tool can re-derive the
# authoritative fields from the exact text the user typed.
_CURRENT_REQUEST_TEXT = ""


# ----------------------------------------------------------------------
# 4. URL generator
# ----------------------------------------------------------------------
def generate_flight_urls(origin: str, destination: str, departure_date: str,
                         return_date: Optional[str], locale: dict) -> dict:
    """Builds clickable Google Flights and Skyscanner deep links for a locale."""
    o, d = origin.lower(), destination.lower()
    sky_dep = departure_date.replace("-", "")[2:]  # YYYY-MM-DD -> YYMMDD

    if return_date:
        query = (f"Flights to {destination.upper()} from {origin.upper()} "
                 f"on {departure_date} returning {return_date}")
        sky_ret = return_date.replace("-", "")[2:]
        skyscanner = (f"https://www.skyscanner.{locale['sky_domain']}"
                      f"/transport/flights/{o}/{d}/{sky_dep}/{sky_ret}/")
    else:
        query = f"Flights to {destination.upper()} from {origin.upper()} on {departure_date}"
        skyscanner = (f"https://www.skyscanner.{locale['sky_domain']}"
                      f"/transport/flights/{o}/{d}/{sky_dep}/")

    google = (f"https://www.google.com/travel/flights?q={urllib.parse.quote(query)}"
              f"&gl={locale['google_gl']}&hl=en&curr={locale['currency']}")
    return {"google_flights": google, "skyscanner": skyscanner}


# ----------------------------------------------------------------------
# 5. Live pricing  (Travelpayouts / Aviasales cached fares)
# ----------------------------------------------------------------------
def fetch_market_offer(origin: str, destination: str, departure_date: Optional[str],
                       return_date: Optional[str], market: str,
                       token: Optional[str] = None) -> Optional[dict]:
    """Cheapest real (cached) offer in USD for one point-of-sale, or None.

    With no departure_date the API scans all upcoming cached dates, so the
    returned offer carries the actual dates it found. `token` overrides the
    TRAVELPAYOUTS_TOKEN env var (config injection); None means "use the env".
    """
    if token is None:
        token = os.environ.get("TRAVELPAYOUTS_TOKEN")
    if not token:
        return None

    params = {
        "origin": origin.upper(),
        "destination": destination.upper(),
        "currency": "usd",       # query all markets in USD so the
        "sorting": "price",      # cross-market comparison is real
        "limit": 30,
        "one_way": "false" if return_date else "true",
        "market": market,
    }
    if departure_date:
        params["departure_at"] = departure_date  # YYYY-MM-DD or YYYY-MM
    if return_date:
        params["return_at"] = return_date  # `price` becomes the round-trip total

    try:
        resp = requests.get(
            f"{TRAVELPAYOUTS_HOST}/aviasales/v3/prices_for_dates",
            params=params,
            headers={"X-Access-Token": token},
            timeout=15,
        )
        resp.raise_for_status()
        offers = resp.json().get("data", [])
        if not offers:
            return None
        best = min(offers, key=lambda o: float(o["price"]))
        return {
            "price_usd": round(float(best["price"]), 2),
            "departure_at": (best.get("departure_at") or "")[:10] or departure_date,
            "return_at": (best.get("return_at") or "")[:10] or return_date,
        }
    except (requests.RequestException, KeyError, ValueError):
        return None


def collect_market_offers(origin_code: str, destination_code: str,
                          departure_date: Optional[str],
                          return_date: Optional[str],
                          token: Optional[str] = None) -> list:
    """Cheapest real offer per market, sorted by price ascending.

    Empty list when no token is available (param overrides the
    TRAVELPAYOUTS_TOKEN env var) or no market has cached fares. Each item is
    {'loc': <locale dict>, 'price_usd', 'departure_at', 'return_at'}.
    """
    if token is None:
        token = os.environ.get("TRAVELPAYOUTS_TOKEN")
    if not token:
        return []
    results = []
    for loc in locales:
        offer = fetch_market_offer(origin_code, destination_code,
                                   departure_date, return_date, loc["market"],
                                   token=token)
        if offer is not None:
            results.append({"loc": loc, **offer})
    results.sort(key=lambda r: r["price_usd"])
    return results


# ----------------------------------------------------------------------
# 6. The flight-finder tool
# ----------------------------------------------------------------------
def flight_finder_tool(origin: str, destination: str, budget: float = 0,
                       departure_date: Optional[str] = None,
                       return_date: Optional[str] = None) -> str:
    """Finds the cheapest real fares across 10 markets and formats a report."""
    # --- reconcile the LLM's args with the literal user text (ground truth) ---
    parsed = parse_request(_CURRENT_REQUEST_TEXT)
    departure_date = parsed["departure_date"] or departure_date
    if parsed["budget"] is not None:
        budget = parsed["budget"]
    if parsed["wants_return"]:
        return_date = parsed["return_date"] or return_date
    else:
        return_date = None  # user didn't ask to return -> force one-way

    # Small models often fill optional fields with placeholder strings.
    _placeholders = {"null", "none", "n/a", ""}
    if isinstance(departure_date, str) and departure_date.strip().lower() in _placeholders:
        departure_date = None
    if isinstance(return_date, str) and return_date.strip().lower() in _placeholders:
        return_date = None

    origin_loc = resolve_location(origin)
    dest_loc = resolve_location(destination)
    problems = []
    if origin_loc is None:
        problems.append(f"origin '{origin}'")
    if dest_loc is None:
        problems.append(f"destination '{destination}'")
    if problems:
        return (f"❓ I couldn't match {' or '.join(problems)} to any city or airport. "
                "Please retry with a nearby major city or a 3-letter IATA code "
                "(e.g. 'Tel Aviv' or 'TLV').")

    is_round_trip = bool(return_date)
    target_budget = float(budget)

    def label(loc: dict) -> str:
        return loc["code"] if loc["name"] == loc["code"] else f"{loc['name']} ({loc['code']})"

    lines = []
    if is_round_trip:
        trip_label = f"Round-Trip ({departure_date} -> {return_date})"
    elif departure_date:
        trip_label = f"One-Way ({departure_date})"
    else:
        trip_label = "One-Way (flexible date — searching cheapest upcoming)"
    lines.append(f"📋 Understood: {label(origin_loc)} -> {label(dest_loc)}, "
                 f"{trip_label}, budget ${target_budget:,.2f}\n")

    # --- query each market for a REAL fare (skip markets with no data) ---
    token_set = bool(os.environ.get("TRAVELPAYOUTS_TOKEN"))
    results = collect_market_offers(origin_loc["code"], dest_loc["code"],
                                    departure_date, return_date)

    if results:
        best = results[0]
        best_dep = best["departure_at"] or departure_date or ""
        lines.append("_Pricing source: Live cached fares via Travelpayouts (USD, lowest available)_\n")

        if len({r["price_usd"] for r in results}) == 1:
            lines.append("ℹ️ Every market returned the same fare — there is no point-of-sale "
                         "arbitrage on this route.\n")

        when = f" departing {best_dep}" if not departure_date and best_dep else ""
        if best["price_usd"] <= target_budget:
            lines.append(f"✅ **Cheapest real fare: ${best['price_usd']:,.2f}**{when} "
                         f"(within your ${target_budget:,.2f} budget), via the "
                         f"{best['loc']['country']} market.")
        else:
            over = best["price_usd"] - target_budget
            lines.append(f"⚠️ **Cheapest real fare: ${best['price_usd']:,.2f}**{when} "
                         f"— ${over:,.2f} over your ${target_budget:,.2f} budget "
                         f"(via the {best['loc']['country']} market).")

        links = generate_flight_urls(origin_loc["code"], dest_loc["code"],
                                     best_dep, best["return_at"], best["loc"])
        lines.append(f"🔗 Google Flights ({best['loc']['country']}): {links['google_flights']}")
        lines.append(f"🔗 Skyscanner ({best['loc']['country']}): {links['skyscanner']}\n")

        lines.append("---")
        lines.append("🌍 **Per-market fares (real, USD):**")
        for r in results[:5]:
            r_dep = r["departure_at"] or departure_date or ""
            l = generate_flight_urls(origin_loc["code"], dest_loc["code"],
                                     r_dep, r["return_at"], r["loc"])
            date_note = f" ({r_dep})" if not departure_date and r_dep else ""
            lines.append(f"* **{r['loc']['country']}:** ${r['price_usd']:,.2f}{date_note} | "
                         f"[Google Flights]({l['google_flights']}) | [Skyscanner]({l['skyscanner']})")

        in_budget = [r for r in results if r["price_usd"] <= target_budget]
        lines.append(f"\n{len(in_budget)} of {len(results)} markets are within budget."
                     if in_budget else
                     "\nNo market is within budget — consider flexible dates or nearby airports.")
        return "\n".join(lines)

    # --- no live data: be honest, don't invent a price ---
    if not token_set:
        reason = "no TRAVELPAYOUTS_TOKEN set, so live pricing is disabled"
    else:
        reason = ("no live cached fares were returned — normal for dates more than "
                  "~11 months out or unpopular routes, since Travelpayouts only "
                  "caches fares people recently searched")
    lines.append(f"_Pricing source: none ({reason})._\n")
    lines.append("I won't invent a price. Use these working links to check real fares yourself:\n")
    lines.append("🌍 **Verify live prices here:**")
    for loc in locales[:5]:
        if departure_date:
            l = generate_flight_urls(origin_loc["code"], dest_loc["code"],
                                     departure_date, return_date, loc)
            lines.append(f"* **{loc['country']}:** [Google Flights]({l['google_flights']}) | "
                         f"[Skyscanner]({l['skyscanner']})")
        else:
            # Without a date the Skyscanner deep link needs no date segment.
            sky = (f"https://www.skyscanner.{loc['sky_domain']}/transport/flights/"
                   f"{origin_loc['code'].lower()}/{dest_loc['code'].lower()}/")
            lines.append(f"* **{loc['country']}:** [Skyscanner]({sky})")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 7. Ollama agent loop  (plain HTTP against the local server, no SDK)
# ----------------------------------------------------------------------
TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "flight_finder_tool",
        "description": ("Find the cheapest real flight fares between two places "
                        "(city names or IATA codes) and compare them to the user's budget."),
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {
                    "type": "string",
                    "description": "Origin exactly as the user wrote it — a city name or IATA code, e.g. 'Tel Aviv' or 'TLV'. Do NOT convert it.",
                },
                "destination": {
                    "type": "string",
                    "description": "Destination exactly as the user wrote it — a city name or IATA code. Do NOT convert it.",
                },
                "budget": {
                    "type": "number",
                    "description": "Maximum total budget in USD. Copy the user's number exactly.",
                },
                "departure_date": {
                    "type": "string",
                    "description": "Outbound date in YYYY-MM-DD, only if the user gave one; otherwise omit.",
                },
                "return_date": {
                    "type": "string",
                    "description": "Return date in YYYY-MM-DD, only if the user mentions a round trip; otherwise omit.",
                },
            },
            "required": ["origin", "destination", "budget"],
        },
    },
}

SYSTEM_PROMPT = (
    "You are a flight-search assistant. Extract the user's origin, destination, "
    "budget, and optional dates, then call flight_finder_tool exactly once. "
    "Pass origin and destination EXACTLY as the user wrote them."
)


def _auth_headers() -> dict:
    """Bearer header for servers behind token auth (e.g. a Nebius Serverless
    AI endpoint with authentication enabled); empty for plain local Ollama."""
    token = os.environ.get("OLLAMA_AUTH_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def ollama_chat(messages: list) -> dict:
    """One non-streaming /api/chat call; returns the response `message` dict."""
    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        headers=_auth_headers(),
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "tools": [TOOL_SCHEMA],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=300,  # generous: first call also loads the model into RAM
    )
    resp.raise_for_status()
    return resp.json()["message"]


def ask_agent(user_input: str) -> str:
    """Runs one flight request through the local model's tool-calling loop."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    for _ in range(3):  # model turn -> tool -> model turn (bounded)
        message = ollama_chat(messages)
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            content = (message.get("content") or "").strip()
            if content:
                return content
            break

        messages.append(message)
        for call in tool_calls:
            args = call.get("function", {}).get("arguments") or {}
            if isinstance(args, str):  # some models return JSON-encoded args
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            report = flight_finder_tool(
                origin=str(args.get("origin", "")),
                destination=str(args.get("destination", "")),
                budget=float(args.get("budget") or 0),
                departure_date=args.get("departure_date"),
                return_date=args.get("return_date"),
            )
            # The report IS the answer. Small local models tend to mangle
            # prices and links when asked to restate a long report, so we
            # return the tool output directly instead of round-tripping it.
            return report

    return "⚠️ The model didn't call the flight search tool — please try rephrasing."


def check_ollama() -> Optional[str]:
    """Returns an error message if the Ollama server or model isn't ready."""
    try:
        resp = requests.get(f"{OLLAMA_HOST}/api/tags",
                            headers=_auth_headers(), timeout=5)
        resp.raise_for_status()
    except requests.RequestException:
        return (f"❌ Can't reach Ollama at {OLLAMA_HOST}.\n"
                "   Start it with:  ollama serve")

    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if not any(n == OLLAMA_MODEL or n.split(":")[0] == OLLAMA_MODEL.split(":")[0]
               for n in names):
        return (f"❌ Model '{OLLAMA_MODEL}' isn't downloaded.\n"
                f"   Pull it with:  ollama pull {OLLAMA_MODEL}")
    return None


def main() -> None:
    """Interactive REPL: ask the user for flight requests until they quit."""
    global _CURRENT_REQUEST_TEXT

    _utf8_stdout()
    print("=" * 60)
    print(f"✈️  Flight Finder Agent (local: {OLLAMA_MODEL} via Ollama)")
    print("=" * 60)

    problem = check_ollama()
    if problem:
        print(problem)
        return

    print("Cities or airport codes both work. Dates are optional. Examples:")
    print('  "Flight from Tel Aviv to London, budget 300 USD"')
    print('  "TLV to NYC on 2026-09-10, returning 2026-09-24, budget $900"')
    print("Type 'quit', 'exit', or press Enter on an empty line to leave.\n")

    while True:
        try:
            user_input = input("✈️  Your flight request: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSafe travels! 👋")
            break

        if not user_input or user_input.lower() in {"quit", "exit", "q"}:
            print("Safe travels! 👋")
            break

        _CURRENT_REQUEST_TEXT = user_input
        try:
            print("\n" + ask_agent(user_input) + "\n")
        except requests.RequestException as exc:
            print(f"\n⚠️  Ollama request failed: {exc}\n")


if __name__ == "__main__":
    main()
