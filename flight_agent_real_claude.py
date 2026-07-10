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


# ----------------------------------------------------------------------
# 1. Locale configuration
# ----------------------------------------------------------------------
# Each locale is a real point-of-sale: a Travelpayouts `market` code, the
# currency that market's booking sites display, the Google Flights region
# code (gl), and the Skyscanner domain suffix.
#
# NOTE: there is deliberately NO `price_multiplier`. The previous version
# invented per-country prices by multiplying one base fare by a made-up
# factor (JP=0.91, FR=0.94, ...), which is why "Best Deal via JP Market:
# $364" never matched any real site. Fares are now fetched per market.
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


# ----------------------------------------------------------------------
# 2. Deterministic request parser  (ground truth, not the LLM)
# ----------------------------------------------------------------------
# The LLM is fine at "Tel Aviv" -> TLV, but unreliable at copying numbers:
# in your run it dropped the return date and changed an $800 budget to
# $1000. Anything we can read literally from the user's text we read here
# and treat as authoritative, overriding the model's guess.
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
# IATA matched case-sensitively (3 uppercase letters) to avoid grabbing
# stop-words like "the"/"and". Lower-case codes / city names fall back to
# whatever the LLM extracted.
_IATA_FROM_RE = re.compile(r"\bfrom\s+([A-Z]{3})\b")
_IATA_TO_RE = re.compile(r"\bto\s+([A-Z]{3})\b")
_RETURN_WORDS = re.compile(r"\b(return|returning|round[\s-]?trip|coming back)\b", re.I)


def parse_request(text: str) -> dict:
    """Extract route, dates and budget directly from the user's literal text."""
    text = text or ""
    dates = _DATE_RE.findall(text)
    wants_return = bool(_RETURN_WORDS.search(text)) or len(dates) >= 2

    parsed = {
        "origin": None,
        "destination": None,
        "departure_date": dates[0] if dates else None,
        "return_date": dates[1] if (wants_return and len(dates) >= 2) else None,
        "budget": None,
        "wants_return": wants_return,
    }

    m = _IATA_FROM_RE.search(text)
    if m:
        parsed["origin"] = m.group(1)
    m = _IATA_TO_RE.search(text)
    if m:
        parsed["destination"] = m.group(1)

    # Budget: a number tied to "budget", or to $/USD/dollars.
    bm = (re.search(r"budget[^\d]{0,15}([0-9][0-9,]*)", text, re.I)
          or re.search(r"\$\s*([0-9][0-9,]*)", text)
          or re.search(r"([0-9][0-9,]*)\s*(?:usd|dollars)\b", text, re.I))
    if bm:
        parsed["budget"] = float(bm.group(1).replace(",", ""))

    return parsed


# Set by main() before each agent call so the tool can re-derive the
# authoritative fields from the exact text the user typed.
_CURRENT_REQUEST_TEXT = ""


# ----------------------------------------------------------------------
# 3. URL generator
# ----------------------------------------------------------------------
def generate_flight_urls(origin: str, destination: str, departure_date: str,
                         return_date: Optional[str], locale: dict) -> dict:
    """Build clickable Google Flights and Skyscanner deep links for a locale."""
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
# 4. Live pricing  (Travelpayouts / Aviasales cached fares)
# ----------------------------------------------------------------------
# Set TRAVELPAYOUTS_TOKEN in .env (free affiliate token) to enable live
# pricing. This API serves CACHED lowest fares for popular near-term
# routes, not real-time quotes, so far-future dates or metro codes can
# legitimately return nothing.
TRAVELPAYOUTS_HOST = os.environ.get("TRAVELPAYOUTS_HOST", "https://api.travelpayouts.com")

# Default ON, but every simulated number is loudly labelled as fake and is
# never presented as a "deal". Set ALLOW_SIMULATED_PRICING=0 to disable.
ALLOW_SIMULATED = os.environ.get("ALLOW_SIMULATED_PRICING", "1") != "0"


def fetch_market_price(origin: str, destination: str, departure_date: str,
                       return_date: Optional[str], market: str) -> Optional[float]:
    """Cheapest real (cached) fare in USD for one point-of-sale, or None."""
    token = os.environ.get("TRAVELPAYOUTS_TOKEN")
    if not token:
        return None

    params = {
        "origin": origin.upper(),
        "destination": destination.upper(),
        "departure_at": departure_date,   # YYYY-MM-DD or YYYY-MM
        "currency": "usd",                # query all markets in USD so the
        "sorting": "price",               # cross-market comparison is real
        "limit": 30,
        "one_way": "false" if return_date else "true",
        "market": market,
    }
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
        return round(min(float(offer["price"]) for offer in offers), 2)
    except (requests.RequestException, KeyError, ValueError):
        return None


def simulated_estimate(is_round_trip: bool) -> float:
    """A rough placeholder. NOT a real fare — only shown clearly labelled."""
    base_one_way = 900.0
    return round(base_one_way * 2, 2) if is_round_trip else base_one_way


# ----------------------------------------------------------------------
# 5. Core agent tool
# ----------------------------------------------------------------------
class FlightSearchQuery(BaseModel):
    origin: str = Field(description="Origin IATA code, e.g. TLV. Convert any city name to its main airport/metro IATA code.")
    destination: str = Field(description="Destination IATA code, e.g. WAS.")
    departure_date: str = Field(description="Outbound date, strictly in YYYY-MM-DD format.")
    budget: float = Field(description="Maximum total budget in USD as a number. Copy the user's number EXACTLY; never round or change it.")
    return_date: Optional[str] = Field(default=None, description="Return date in YYYY-MM-DD for round trips. Include only if the user mentions returning / a round trip; otherwise omit entirely.")


@tool(args_schema=FlightSearchQuery, return_direct=True)
def flight_hunter_tool(origin: str, destination: str, departure_date: str,
                       budget: float, return_date: Optional[str] = None) -> str:
    """Find the cheapest real fares for a route across regional points of sale and compare them to the budget."""
    # --- reconcile the LLM's args with the literal user text (ground truth) ---
    parsed = parse_request(_CURRENT_REQUEST_TEXT)
    origin = parsed["origin"] or origin
    destination = parsed["destination"] or destination
    departure_date = parsed["departure_date"] or departure_date
    if parsed["budget"] is not None:
        budget = parsed["budget"]
    if parsed["wants_return"]:
        return_date = parsed["return_date"] or return_date
    else:
        return_date = None  # user didn't ask to return -> force one-way

    if isinstance(return_date, str) and return_date.strip().lower() in {"null", "none", "n/a", ""}:
        return_date = None

    is_round_trip = bool(return_date)
    target_budget = float(budget)

    lines = []
    trip_label = (f"Round-Trip ({departure_date} -> {return_date})"
                  if is_round_trip else f"One-Way ({departure_date})")
    lines.append(f"📋 Understood: {origin} -> {destination}, {trip_label}, "
                 f"budget ${target_budget:,.2f}\n")

    # --- query each market for a REAL fare (skip markets with no data) ---
    token_set = bool(os.environ.get("TRAVELPAYOUTS_TOKEN"))
    results = []
    if token_set:
        for loc in locales:
            price = fetch_market_price(origin, destination, departure_date, return_date, loc["market"])
            if price is not None:
                results.append({"loc": loc, "price_usd": price})

    if results:
        results.sort(key=lambda r: r["price_usd"])
        best = results[0]
        lines.append("_Pricing source: Live cached fares via Travelpayouts (USD, lowest available)_\n")

        if len({r["price_usd"] for r in results}) == 1:
            lines.append("ℹ️ Every market returned the same fare — there is no point-of-sale "
                         "arbitrage on this route.\n")

        if best["price_usd"] <= target_budget:
            lines.append(f"✅ **Cheapest real fare: ${best['price_usd']:,.2f}** "
                         f"(within your ${target_budget:,.2f} budget), via the "
                         f"{best['loc']['country']} market.")
        else:
            over = best["price_usd"] - target_budget
            lines.append(f"⚠️ **Cheapest real fare: ${best['price_usd']:,.2f}** "
                         f"— ${over:,.2f} over your ${target_budget:,.2f} budget "
                         f"(via the {best['loc']['country']} market).")

        links = generate_flight_urls(origin, destination, departure_date, return_date, best["loc"])
        lines.append(f"🔗 Google Flights ({best['loc']['country']}): {links['google_flights']}")
        lines.append(f"🔗 Skyscanner ({best['loc']['country']}): {links['skyscanner']}\n")

        lines.append("---")
        lines.append("🌍 **Per-market fares (real, USD):**")
        for r in results[:5]:
            l = generate_flight_urls(origin, destination, departure_date, return_date, r["loc"])
            lines.append(f"* **{r['loc']['country']}:** ${r['price_usd']:,.2f} | "
                         f"[Google Flights]({l['google_flights']}) | [Skyscanner]({l['skyscanner']})")
        return "\n".join(lines)

    # --- no live data: be honest, don't invent a "deal" ---
    if not token_set:
        reason = "no TRAVELPAYOUTS_TOKEN set, so live pricing is disabled"
    else:
        reason = ("no live cached fares were returned — normal for dates more than "
                  "~11 months out, or for metro codes like WAS, since Travelpayouts "
                  "only caches near-term popular routes")
    lines.append(f"_Pricing source: none ({reason})._\n")
    lines.append("I won't invent a price. Use these working links to check real fares yourself:\n")

    if ALLOW_SIMULATED:
        est = simulated_estimate(is_round_trip)
        lines.append(f"🧪 Rough ESTIMATE only — NOT a real fare, do not book on this: ~${est:,.2f}\n")

    lines.append("🌍 **Verify live prices here:**")
    for loc in locales[:5]:
        l = generate_flight_urls(origin, destination, departure_date, return_date, loc)
        lines.append(f"* **{loc['country']}:** [Google Flights]({l['google_flights']}) | "
                     f"[Skyscanner]({l['skyscanner']})")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 6. Initialization & execution
# ----------------------------------------------------------------------
load_dotenv()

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
        "departure date, optional return date, and budget, then call flight_hunter_tool "
        "EXACTLY once and return its output verbatim as your final answer.\n"
        "Rules: convert city names to IATA codes; copy dates and the budget number exactly "
        "as written; include return_date only when the user mentions returning or a round "
        "trip, otherwise omit it. Never call the tool more than once.\n\n"
        "Example: 'Flight from Tel Aviv to Washington 2026-08-15 returning 2026-08-29, "
        "budget 800 USD' -> origin=TLV, destination=WAS, departure_date=2026-08-15, "
        "return_date=2026-08-29, budget=800."
    ),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

tools = [flight_hunter_tool]
agent = create_tool_calling_agent(client, tools, prompt)
# verbose=False: with return_direct=True, verbose printing duplicated the
# whole report (you saw it twice). main() prints the final output once.
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)


def main() -> None:
    """Interactive REPL: ask the user for flight requests until they quit."""
    global _CURRENT_REQUEST_TEXT

    print("=" * 60)
    print("✈️  Flight Hunter Agent")
    print("=" * 60)
    print("Describe your trip on ONE line, e.g.:")
    print('  "Find a flight from TLV to WAS leaving 2026-08-15 and returning '
          '2026-08-29. Budget 800 USD."')
    print("Live pricing needs a free TRAVELPAYOUTS_TOKEN in your .env file.")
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
