"""Flight Finder Agent — Claude edition.

Same flight-finding capabilities as flight_finder_agent.py (city names or IATA
codes, optional dates, budget, per-market live fares via Travelpayouts), but
the LLM is Claude called live through the official Anthropic SDK — no Nebius,
no LangChain. The agent loop is handled by the SDK's tool runner.

Auth: the zero-arg Anthropic() client resolves credentials automatically —
ANTHROPIC_API_KEY (e.g. from .env), ANTHROPIC_AUTH_TOKEN, or an `ant auth
login` profile. No credential is ever passed to this code explicitly.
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

import anthropic
from anthropic import beta_tool
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-opus-4-8"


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
# 3. URL generator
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
# 4. Live pricing  (Travelpayouts / Aviasales cached fares)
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
# 5. Agent tool  (schema auto-generated from the signature by @beta_tool)
# ----------------------------------------------------------------------
@beta_tool
def flight_finder_tool(origin: str, destination: str, budget: float,
                       departure_date: Optional[str] = None,
                       return_date: Optional[str] = None) -> str:
    """Find the cheapest real fares between two places across 10 regional points of sale and compare them to the user's budget.

    Args:
        origin: Origin exactly as the user wrote it — an IATA code or a city name, e.g. 'TLV' or 'Tel Aviv'. Do NOT convert it.
        destination: Destination exactly as the user wrote it — an IATA code or a city name. Do NOT convert it.
        budget: Maximum total budget in USD. Copy the user's number exactly.
        departure_date: Outbound date in YYYY-MM-DD, only if the user gave one; otherwise omit to search all upcoming dates.
        return_date: Return date in YYYY-MM-DD, only if the user mentions returning / a round trip; otherwise omit.
    """
    # Normalize placeholder strings the model might send for optional fields.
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
        return (f"ERROR: could not match {' or '.join(problems)} to any city or "
                "airport. Ask the user for a nearby major city or a 3-letter IATA code.")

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
    lines.append("Do not invent a price. Give the user these links to check real fares:\n")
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
# 6. Claude client & agent loop
# ----------------------------------------------------------------------
# Zero-arg client: resolves ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an
# `ant auth login` profile automatically.
client = anthropic.Anthropic()

SYSTEM_PROMPT = (
    "You are a flight-search assistant. Extract the user's origin, destination, "
    "budget, and optional dates, then call flight_finder_tool exactly once.\n"
    "Rules: pass origin and destination EXACTLY as the user wrote them (city name "
    "or airport code — the tool resolves them itself); copy dates and the budget "
    "number exactly as written; include return_date only when the user mentions "
    "returning or a round trip; omit dates the user didn't give.\n"
    "Present the tool's report to the user unchanged — keep every price, link, and "
    "emoji intact. If the tool reports an error, relay it politely instead."
)


def ask_agent(user_input: str) -> str:
    """Runs one flight request through Claude's tool-calling loop."""
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[flight_finder_tool],
        messages=[{"role": "user", "content": user_input}],
    )
    final_text = ""
    for message in runner:
        text = "".join(b.text for b in message.content if b.type == "text")
        if text.strip():
            final_text = text
    return final_text or "⚠️ The agent returned no answer — please try rephrasing."


def main() -> None:
    """Interactive REPL: ask the user for flight requests until they quit."""
    print("=" * 60)
    print("✈️  Flight Finder Agent (Claude edition)")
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

        try:
            print("\n" + ask_agent(user_input) + "\n")
        except (anthropic.AuthenticationError, TypeError):
            # TypeError = the SDK found no credentials at all (raised before
            # any HTTP call); AuthenticationError = credentials were rejected.
            print("\n🔑 No valid Anthropic credentials found. Either add "
                  "ANTHROPIC_API_KEY=... to your .env file, or run `ant auth login`.\n")
        except anthropic.RateLimitError:
            print("\n⏳ Rate limited by the API — wait a moment and try again.\n")
        except anthropic.APIStatusError as exc:
            print(f"\n⚠️  API error {exc.status_code}: {exc.message}\n")
        except anthropic.APIConnectionError:
            print("\n🌐 Network error reaching the Anthropic API — check your connection.\n")


if __name__ == "__main__":
    main()
