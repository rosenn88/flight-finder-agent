"""Live tests — network and/or secrets required. Excluded from the offline
gate via `pytest -m "not e2e"`; run them explicitly with `pytest -m e2e`."""

import os

import pytest

from flight_finder import run
from flight_finder.config import Settings

pytestmark = pytest.mark.e2e


@pytest.mark.skipif(not os.environ.get("TRAVELPAYOUTS_TOKEN"),
                    reason="needs TRAVELPAYOUTS_TOKEN")
def test_live_travelpayouts_pricing():
    settings = Settings(pricing_backend="travelpayouts", llm_backend="heuristic")
    result = run({"origin": "TLV", "destination": "LON"}, settings)
    assert result["ok"] is True
    # Either real fares came back, or the honest no-cached-fares fallback.
    assert result["offers"] or result["verify_links"]
    if result["offers"]:
        assert result["pricing_source"] == "travelpayouts_cached_fares"


def test_live_city_name_resolution():
    """Autocomplete API (keyless, but network)."""
    settings = Settings(_env_file=None, pricing_backend="mock",
                        llm_backend="heuristic")
    result = run({"origin": "Tel Aviv", "destination": "New York"}, settings)
    assert result["query"]["origin"]["code"] == "TLV"
    assert result["query"]["destination"]["code"] == "NYC"
