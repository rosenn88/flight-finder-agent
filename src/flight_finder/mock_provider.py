"""Offline simulated pricing engine — the keyless default.

Produces deterministic per-market fares in the exact shape of
core.collect_market_offers, so the rest of the pipeline (budget check,
links, summary) is identical to the live path. Prices are a stable hash of
the route: the same request always yields the same offers (good for tests),
different routes yield different-looking ones (good for demos). Responses
that used this engine say so via ``"pricing_source": "simulated"`` — a
consumer can always tell simulated numbers from real Travelpayouts fares.
"""

import hashlib
from datetime import date, timedelta
from typing import Optional

from flight_finder.core import locales


def _seed(origin_code: str, dest_code: str) -> int:
    key = f"{origin_code.upper()}-{dest_code.upper()}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def collect_market_offers(origin_code: str, destination_code: str,
                          departure_date: Optional[str],
                          return_date: Optional[str]) -> list:
    seed = _seed(origin_code, destination_code)
    one_way = 120 + seed % 700                      # stable per route
    base_price = one_way * (1.8 if return_date else 1.0)
    departure_at = departure_date or (
        date.today() + timedelta(days=21 + seed % 40)).isoformat()

    results = []
    for i, loc in enumerate(locales):
        factor = 0.92 + ((seed >> i) % 17) / 100    # 0.92 .. 1.08 per market
        results.append({
            "loc": loc,
            "price_usd": round(base_price * factor, 2),
            "departure_at": departure_at,
            "return_at": return_date,
        })
    results.sort(key=lambda r: r["price_usd"])
    return results
