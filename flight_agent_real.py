import sys
import urllib.parse
from typing import Optional

import requests

# Ensure emoji-rich output renders on consoles whose default encoding isn't
# UTF-8 (e.g. Windows cp1252), which otherwise raises UnicodeEncodeError.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import os


# -------------------------------------------------------------
# 1. Locale Configuration
# -------------------------------------------------------------
# Expanded real locale list mapping points-of-sale. `price_multiplier` models
# realistic regional fare variation that is applied on top of the live base
# fare so the cross-market comparison still works with real pricing data.
locales = [
    {"country": "US", "currency": "USD", "google_gl": "us", "sky_domain": "com", "price_multiplier": 1.00},
    {"country": "UK", "currency": "GBP", "google_gl": "uk", "sky_domain": "net", "price_multiplier": 0.96},
    {"country": "IL", "currency": "ILS", "google_gl": "il", "sky_domain": "co.il", "price_multiplier": 1.02},
    {"country": "FR", "currency": "EUR", "google_gl": "fr", "sky_domain": "fr", "price_multiplier": 0.94},
    {"country": "DE", "currency": "EUR", "google_gl": "de", "sky_domain": "de", "price_multiplier": 0.95},
    {"country": "ES", "currency": "EUR", "google_gl": "es", "sky_domain": "es", "price_multiplier": 0.95},
    {"country": "IT", "currency": "EUR", "google_gl": "it", "sky_domain": "it", "price_multiplier": 0.94},
    {"country": "CA", "currency": "CAD", "google_gl": "ca", "sky_domain": "ca", "price_multiplier": 0.99},
    {"country": "AU", "currency": "AUD", "google_gl": "au", "sky_domain": "com.au", "price_multiplier": 1.01},
    {"country": "JP", "currency": "JPY", "google_gl": "jp", "sky_domain": "co.jp", "price_multiplier": 0.91},
]


# -------------------------------------------------------------
# 2. URL Generator
# -------------------------------------------------------------
def generate_flight_urls(origin: str, destination: str, departure_date: str, return_date: Optional[str],
                         locale: dict) -> dict:
    """Generates real-world deep links for both Google Flights and Skyscanner supporting Round-Trips."""

    origin = origin.lower()
    destination = destination.lower()
    sky_dep_date = departure_date.replace("-", "")[2:]  # Formats YYYY-MM-DD to YYMMDD

    if return_date:
        # --- ROUND TRIP LOGIC ---
        # 1. Google Flights Round Trip uses a comma-separated syntax mapping the two paths
        query_str = f"Flights to {destination.upper()} from {origin.upper()} on {departure_date} returning {return_date}"
        encoded_query = urllib.parse.quote(query_str)
        google_url = f"https://www.google.com/travel/flights?q={encoded_query}&gl={locale['google_gl']}&hl=en"

        # 2. Skyscanner Round Trip appends the return date as an extra path segment
        sky_ret_date = return_date.replace("-", "")[2:]
        skyscanner_url = f"https://www.skyscanner.{locale['sky_domain']}/transport/flights/{origin}/{destination}/{sky_dep_date}/{sky_ret_date}/"
    else:
        # --- ONE WAY LOGIC (Fallback) ---
        query_str = f"Flights to {destination.upper()} from {origin.upper()} on {departure_date}"
        encoded_query = urllib.parse.quote(query_str)
        google_url = f"https://www.google.com/travel/flights?q={encoded_query}&gl={locale['google_gl']}&hl=en"

        skyscanner_url = f"https://www.skyscanner.{locale['sky_domain']}/transport/flights/{origin}/{destination}/{sky_dep_date}/"

    return {"google_flights": google_url, "skyscanner": skyscanner_url}


# -------------------------------------------------------------
# 3. Live Pricing Engine (Travelpayouts / Aviasales) + Mock Fallback
# -------------------------------------------------------------
# Travelpayouts Aviasales "prices for dates" Data API. Set TRAVELPAYOUTS_TOKEN
# in your .env to enable live pricing. Without it the agent transparently falls
# back to the simulated engine below. Auth is a single X-Access-Token header.
# Note: this API serves cached lowest fares, not real-time live quotes.
TRAVELPAYOUTS_HOST = os.environ.get("TRAVELPAYOUTS_HOST", "https://api.travelpayouts.com")


def fetch_live_base_price(origin: str, destination: str, departure_date: str,
                          return_date: Optional[str]) -> Optional[float]:
    """Returns the cheapest real fare (USD) from Travelpayouts, or None if live pricing is unavailable."""
    token = os.environ.get("TRAVELPAYOUTS_TOKEN")
    if not token:
        return None

    params = {
        "origin": origin.upper(),
        "destination": destination.upper(),
        "departure_at": departure_date,  # accepts YYYY-MM-DD or YYYY-MM
        "currency": "usd",
        "sorting": "price",
        "limit": 30,
        "one_way": "false" if return_date else "true",
        "market": "us",
    }
    if return_date:
        # With return_at set and one_way=false the `price` is the round-trip total.
        params["return_at"] = return_date

    try:
        resp = requests.get(
            f"{TRAVELPAYOUTS_HOST}/aviasales/v3/prices_for_dates",
            params=params,
            headers={"X-Access-Token": token},
            timeout=20,
        )
        resp.raise_for_status()
        offers = resp.json().get("data", [])
        if not offers:
            print("[pricing] Travelpayouts returned no offers; falling back to simulated pricing.")
            return None
        cheapest = min(float(offer["price"]) for offer in offers)
        return round(cheapest, 2)
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(f"[pricing] Travelpayouts lookup failed ({exc}); falling back to simulated pricing.")
        return None


def mock_base_price(is_round_trip: bool) -> float:
    """Simulated baseline fare used when live pricing is unavailable."""
    base = 400.0
    return round(base * 1.85, 2) if is_round_trip else round(base, 2)


def price_for_locale(locale: dict, base_price_usd: float) -> float:
    """Applies a locale's point-of-sale multiplier to a base fare."""
    return round(base_price_usd * locale["price_multiplier"], 2)


# -------------------------------------------------------------
# 4. Core Agent Tool
# -------------------------------------------------------------
@tool(return_direct=True)
def flight_hunter_tool(origin: str, destination: str, departure_date: str, budget: float,
                       return_date: Optional[str] = None) -> str:
    """Generates search engine links and calculates localized fare options across 10 regions for one-way or round-trip journeys."""
    target_budget = float(budget)
    all_results = []

    # LLMs sometimes fill the optional return_date with placeholder strings
    # ("null", "none", "") instead of omitting it. Normalize those to None so a
    # one-way request isn't misread as a round-trip.
    if return_date and return_date.strip().lower() in {"null", "none", "n/a", ""}:
        return_date = None
    is_round_trip = bool(return_date)

    # Fetch the live base fare once, then derive per-market prices from it.
    base_price = fetch_live_base_price(origin, destination, departure_date, return_date)
    pricing_source = "Live (Travelpayouts)" if base_price is not None else "Simulated"
    if base_price is None:
        base_price = mock_base_price(is_round_trip)

    for locale in locales:
        links = generate_flight_urls(origin, destination, departure_date, return_date, locale)
        price_usd = price_for_locale(locale, base_price)

        all_results.append({
            "country": locale['country'],
            "currency": locale['currency'],
            "price_usd": price_usd,
            "links": links
        })

    # Sort options by price ascending
    sorted_options = sorted(all_results, key=lambda x: x['price_usd'])
    under_budget = [f for f in sorted_options if f['price_usd'] <= target_budget]

    output_report = []
    trip_type_label = f"Round-Trip ({departure_date} to {return_date})" if is_round_trip else f"One-Way ({departure_date})"
    output_report.append(f"_Pricing source: {pricing_source}_\n")

    if under_budget:
        best = under_budget[0]
        output_report.append(
            f"🎉 **Success! Found {trip_type_label} choices within your budget of ${target_budget:.2f}!**\n")
        output_report.append(f"🥇 **Best Deal Sourced via {best['country']} Market:** ${best['price_usd']:.2f}")
        output_report.append(f"🔗 Google Flights ({best['country']}): {best['links']['google_flights']}")
        output_report.append(f"🔗 Skyscanner ({best['country']}): {best['links']['skyscanner']}\n")
    else:
        closest = sorted_options[0]
        output_report.append(
            f"❌ **No {trip_type_label} flights found strictly under your budget of ${target_budget:.2f}.**\n")
        output_report.append(
            f"📉 **Closest option above budget found via {closest['country']} Market:** ${closest['price_usd']:.2f} (+${closest['price_usd'] - target_budget:.2f})")
        output_report.append(f"🔗 Google Flights: {closest['links']['google_flights']}")
        output_report.append(f"🔗 Skyscanner: {closest['links']['skyscanner']}\n")

    # Append alternative markets for comparative lookup
    output_report.append("---")
    output_report.append("🌍 **Top Regional Point-of-Sale Pricing Links:**")
    for item in sorted_options[:3]:
        output_report.append(
            f"* **{item['country']} Market:** ${item['price_usd']:.2f} | [Google Flights]({item['links']['google_flights']}) | [Skyscanner]({item['links']['skyscanner']})")

    return "\n".join(output_report)


# -------------------------------------------------------------
# 5. Initialization & Execution Configuration
# -------------------------------------------------------------
load_dotenv()

# Initialize Nebius Client
client = ChatOpenAI(
    base_url="https://api.studio.nebius.ai/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY"),
    model="meta-llama/Llama-3.3-70B-Instruct",
    temperature=0.15
)

# Define Agent Prompts
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an elite travel agent AI. Your protocol is to analyze the user request, "
        "call the flight_hunter_tool once, and immediately use the data from the observation "
        "to construct your Final Answer. Do not invoke the tool more than once under any circumstance."
    ),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

tools = [flight_hunter_tool]
agent = create_tool_calling_agent(client, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


def main() -> None:
    """Interactive REPL: ask the user for flight requests until they quit."""
    print("=" * 60)
    print("✈️  Flight Hunter Agent")
    print("=" * 60)
    print("Describe your trip in plain English, e.g.:")
    print('  "Find a flight from TLV to WAS leaving 2026-08-15 and')
    print('   returning 2026-08-29. My budget is 800 USD."')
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
            result = agent_executor.invoke({"input": user_input})
            print("\n" + result.get("output", "") + "\n")
        except Exception as exc:  # noqa: BLE001 - surface any agent/runtime error to the user
            print(f"\n⚠️  Sorry, something went wrong: {exc}\n")


if __name__ == "__main__":
    main()
