"""The simulated pricing engine: deterministic, well-shaped, clearly fake."""

from flight_finder import mock_provider


def test_deterministic_for_same_route():
    a = mock_provider.collect_market_offers("TLV", "NYC", "2026-09-10", "2026-09-24")
    b = mock_provider.collect_market_offers("TLV", "NYC", "2026-09-10", "2026-09-24")
    assert a == b


def test_sorted_and_covers_all_markets():
    offers = mock_provider.collect_market_offers("TLV", "LON", "2026-09-10", None)
    assert len(offers) == 10
    prices = [o["price_usd"] for o in offers]
    assert prices == sorted(prices)
    assert {o["loc"]["market"] for o in offers} == {
        "us", "gb", "il", "fr", "de", "es", "it", "ca", "au", "jp"}


def test_respects_given_dates_and_round_trip_premium():
    one_way = mock_provider.collect_market_offers("TLV", "NYC", "2026-09-10", None)
    round_trip = mock_provider.collect_market_offers("TLV", "NYC",
                                                     "2026-09-10", "2026-09-24")
    assert all(o["departure_at"] == "2026-09-10" for o in one_way)
    assert all(o["return_at"] is None for o in one_way)
    assert all(o["return_at"] == "2026-09-24" for o in round_trip)
    assert round_trip[0]["price_usd"] > one_way[0]["price_usd"]


def test_different_routes_price_differently():
    a = mock_provider.collect_market_offers("TLV", "NYC", "2026-09-10", None)
    b = mock_provider.collect_market_offers("TLV", "BKK", "2026-09-10", None)
    assert a[0]["price_usd"] != b[0]["price_usd"]


def test_flexible_date_gets_a_synthetic_upcoming_date():
    offers = mock_provider.collect_market_offers("TLV", "LON", None, None)
    assert all(o["departure_at"] for o in offers)
