"""Flight Finder Agent.

An interactive agent that searches flights from an origin to a destination
within a set budget. Origin and destination may be given either as IATA
airport codes ("TLV", "JFK") or as plain city names ("Tel Aviv", "new york"):
city names are resolved to IATA codes via the free Travelpayouts autocomplete
API, so the LLM never has to guess a code. Dates are optional — without one
the agent finds the cheapest upcoming date on the route.

Builds on flight_agent_real_claude.py: per-market live cached fares via
Travelpayouts (TRAVELPAYOUTS_TOKEN in .env), deterministic parsing of numbers
from the user's literal text, and honest output when no live data exists.
"""

import os
import re
import sys
import urllib.parse
from typing import Optional

import requests

# Emoji-safe stdout on consoles whose default encoding isn't UTF-8
# (e.g. Windows cp1252), which otherwise raises UnicodeEncodeError.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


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
        # Prefer a city match; otherwise take the first airport.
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
# The LLM handles city names well but is unreliable at copying numbers, so
# dates and the budget are re-read from the user's literal text and treated
# as authoritative.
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
                       return_date: Optional[str], market: str) -> Optional[dict]:
    """Cheapest real (cached) offer in USD for one point-of-sale, or None.

    With no departure_date the API scans all upcoming cached dates, so the
    returned offer carries the actual dates it found.
    """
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


# ----------------------------------------------------------------------
# 6. Core agent tool
# ----------------------------------------------------------------------
class FlightSearchQuery(BaseModel):
    origin: str = Field(description="Origin exactly as the user wrote it — an IATA code or a city name, e.g. 'TLV' or 'Tel Aviv'. Do NOT convert it.")
    destination: str = Field(description="Destination exactly as the user wrote it — an IATA code or a city name. Do NOT convert it.")
    budget: float = Field(description="Maximum total budget in USD as a number. Copy the user's number EXACTLY; never round or change it.")
    departure_date: Optional[str] = Field(default=None, description="Outbound date in YYYY-MM-DD, only if the user gave one; otherwise omit.")
    return_date: Optional[str] = Field(default=None, description="Return date in YYYY-MM-DD, only if the user mentions returning / a round trip; otherwise omit.")


@tool(args_schema=FlightSearchQuery, return_direct=True)
def flight_finder_tool(origin: str, destination: str, budget: float,
                       departure_date: Optional[str] = None,
                       return_date: Optional[str] = None) -> str:
    """Find the cheapest real fares between two places (city names or IATA codes) across regional points of sale and compare them to the budget."""
    # --- reconcile the LLM's args with the literal user text (ground truth) ---
    parsed = parse_request(_CURRENT_REQUEST_TEXT)
    departure_date = parsed["departure_date"] or departure_date
    if parsed["budget"] is not None:
        budget = parsed["budget"]
    if parsed["wants_return"]:
        return_date = parsed["return_date"] or return_date
    else:
        return_date = None  # user didn't ask to return -> force one-way

    # LLMs sometimes fill optional fields with placeholder strings instead of
    # omitting them; normalize those to None.
    _placeholders = {"null", "none", "n/a", ""}
    if isinstance(departure_date, str) and departure_date.strip().lower() in _placeholders:
        departure_date = None
    if isinstance(return_date, str) and return_date.strip().lower() in _placeholders:
        return_date = None

    # --- resolve locations (city name or IATA code) ---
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
    results = []
    if token_set:
        for loc in locales:
            offer = fetch_market_offer(origin_loc["code"], dest_loc["code"],
                                       departure_date, return_date, loc["market"])
            if offer is not None:
                results.append({"loc": loc, **offer})

    if results:
        results.sort(key=lambda r: r["price_usd"])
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

    link_date = departure_date or "anytime"
    lines.append("🌍 **Verify live prices here:**")
    for loc in locales[:5]:
        l = generate_flight_urls(origin_loc["code"], dest_loc["code"],
                                 departure_date or "", return_date, loc)
        if departure_date:
            lines.append(f"* **{loc['country']}:** [Google Flights]({l['google_flights']}) | "
                         f"[Skyscanner]({l['skyscanner']})")
        else:
            # Without a date the Skyscanner deep link needs no date segment.
            sky = (f"https://www.skyscanner.{loc['sky_domain']}/transport/flights/"
                   f"{origin_loc['code'].lower()}/{dest_loc['code'].lower()}/")
            lines.append(f"* **{loc['country']}:** [Skyscanner]({sky})")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 7. Initialization & execution
# ----------------------------------------------------------------------
client = ChatOpenAI(
    base_url="https://api.studio.nebius.ai/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY"),
    model="meta-llama/Llama-3.3-70B-Instruct",
    temperature=0,  # deterministic argument extraction
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a flight-search assistant. Extract the user's origin, destination, "
        "budget, and optional dates, then call flight_finder_tool EXACTLY once and "
        "return its output verbatim as your final answer.\n"
        "Rules: pass origin and destination EXACTLY as the user wrote them (city name "
        "or airport code — the tool resolves them itself); copy dates and the budget "
        "number exactly as written; include return_date only when the user mentions "
        "returning or a round trip; omit dates the user didn't give. Never call the "
        "tool more than once.\n\n"
        "Example: 'Flight from Tel Aviv to london, budget 400 USD' -> "
        "origin='Tel Aviv', destination='london', budget=400."
    ),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

tools = [flight_finder_tool]
agent = create_tool_calling_agent(client, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)


def main() -> None:
    """Interactive REPL: ask the user for flight requests until they quit."""
    global _CURRENT_REQUEST_TEXT

    print("=" * 60)
    print("✈️  Flight Finder Agent")
    print("=" * 60)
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

        # Hand the exact text to the tool's deterministic parser.
        _CURRENT_REQUEST_TEXT = user_input
        try:
            result = agent_executor.invoke({"input": user_input})
            print("\n" + result.get("output", "") + "\n")
        except Exception as exc:  # noqa: BLE001 - surface any runtime error
            print(f"\n⚠️  Sorry, something went wrong: {exc}\n")


if __name__ == "__main__":
    main()
