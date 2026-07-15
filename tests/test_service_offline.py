"""The keyless offline mode end to end: run() with zero secrets, no network."""

from flight_finder import FlightResult, run
from flight_finder.config import Settings


def test_structured_round_trip(offline_settings):
    result = run({"origin": "TLV", "destination": "NYC", "budget": 100000,
                  "departure_date": "2026-09-10", "return_date": "2026-09-24"},
                 offline_settings)
    assert result["ok"] is True
    assert result["llm_used"] is False
    assert result["pricing_source"] == "simulated"
    assert result["query"]["origin"]["code"] == "TLV"
    assert result["query"]["destination"]["code"] == "NYC"
    assert result["query"]["trip_type"] == "round_trip"
    assert len(result["offers"]) == 10
    prices = [o["price_usd"] for o in result["offers"]]
    assert prices == sorted(prices)
    assert result["best_offer"] == result["offers"][0]
    assert result["within_budget_count"] == 10
    assert all(o["departure_at"] == "2026-09-10" and o["return_at"] == "2026-09-24"
               for o in result["offers"])
    assert "simulated" in result["summary"]
    # The reply itself re-validates against the exported contract model.
    FlightResult.model_validate(result)


def test_no_budget_means_no_budget_fields(offline_settings):
    result = run({"origin": "TLV", "destination": "LON"}, offline_settings)
    assert result["within_budget_count"] is None
    assert all(o["within_budget"] is None for o in result["offers"])
    assert result["query"]["budget_usd"] is None


def test_free_text_heuristic_needs_no_llm(offline_settings):
    result = run({"request": "from TLV to LON on 2026-09-10, "
                             "returning 2026-09-24, budget $900"},
                 offline_settings)
    assert result["ok"] is True
    assert result["llm_used"] is False        # heuristic, not an LLM
    assert result["query"]["origin"]["code"] == "TLV"
    assert result["query"]["destination"]["code"] == "LON"
    assert result["query"]["trip_type"] == "round_trip"
    assert result["query"]["budget_usd"] == 900.0
    assert result["query"]["departure_date"] == "2026-09-10"


def test_free_text_x_to_y_form(offline_settings):
    result = run({"request": "TLV to NYC budget $500"}, offline_settings)
    assert result["query"]["origin"]["code"] == "TLV"
    assert result["query"]["destination"]["code"] == "NYC"
    assert result["query"]["budget_usd"] == 500.0
    assert result["query"]["trip_type"] == "one_way"


def test_explicit_fields_win_over_free_text(offline_settings):
    result = run({"origin": "TLV", "destination": "LON", "budget": 250,
                  "request": "from AAA to BBB budget $9,999"}, offline_settings)
    # Structured fields present -> the free text is not even consulted.
    assert result["query"]["origin"]["code"] == "TLV"
    assert result["query"]["destination"]["code"] == "LON"
    assert result["query"]["budget_usd"] == 250.0


def test_pricing_backend_none_gives_verify_links():
    settings = Settings(_env_file=None, pricing_backend="none",
                        llm_backend="heuristic")
    result = run({"origin": "TLV", "destination": "NYC",
                  "departure_date": "2026-09-10"}, settings)
    assert result["ok"] is True
    assert result["offers"] == [] and result["best_offer"] is None
    assert result["pricing_source"] is None
    assert "disabled" in result["pricing_unavailable_reason"]
    assert len(result["verify_links"]) == 5
    FlightResult.model_validate(result)


def test_travelpayouts_without_token_is_honest():
    settings = Settings(_env_file=None, pricing_backend="travelpayouts",
                        travelpayouts_token="", llm_backend="heuristic")
    result = run({"origin": "TLV", "destination": "NYC"}, settings)
    assert result["offers"] == []
    assert "TRAVELPAYOUTS_TOKEN not set" in result["pricing_unavailable_reason"]


def test_default_settings_resolve_to_offline_backends():
    settings = Settings(_env_file=None, travelpayouts_token="",
                        nebius_endpoint_url="", ollama_host_url="")
    assert settings.resolved_pricing_backend() == "mock"
    assert settings.resolved_llm_backend() == "heuristic"
