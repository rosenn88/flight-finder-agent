"""The request side of the contract: FlightRequest validation."""

import pytest
from pydantic import ValidationError

from flight_finder import BadRequest, FlightRequest, run


def test_minimal_structured_request_is_valid():
    req = FlightRequest.model_validate({"origin": "TLV", "destination": "NYC"})
    assert req.origin == "TLV" and req.destination == "NYC"
    assert req.budget is None and req.departure_date is None


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError, match="depart_date"):
        FlightRequest.model_validate(
            {"origin": "TLV", "destination": "NYC", "depart_date": "2026-09-10"})


def test_bad_date_format_is_rejected():
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        FlightRequest.model_validate(
            {"origin": "TLV", "destination": "NYC", "departure_date": "10/09/2026"})


def test_return_before_departure_is_rejected():
    with pytest.raises(ValidationError, match="before departure_date"):
        FlightRequest.model_validate(
            {"origin": "TLV", "destination": "NYC",
             "departure_date": "2026-09-24", "return_date": "2026-09-10"})


def test_junk_budget_is_rejected():
    with pytest.raises(ValidationError, match="number in USD"):
        FlightRequest.model_validate(
            {"origin": "TLV", "destination": "NYC", "budget": "cheap"})


def test_placeholders_and_nonpositive_budget_become_none():
    req = FlightRequest.model_validate(
        {"origin": "TLV", "destination": "NYC",
         "departure_date": "null", "return_date": "N/A", "budget": 0})
    assert req.departure_date is None
    assert req.return_date is None
    assert req.budget is None


def test_empty_request_is_rejected():
    with pytest.raises(ValidationError, match="origin"):
        FlightRequest.model_validate({})


def test_run_wraps_validation_errors_in_badrequest(offline_settings):
    with pytest.raises(BadRequest, match="invalid request"):
        run({"origin": "TLV"}, offline_settings)
    with pytest.raises(BadRequest, match="JSON object"):
        run(["not", "a", "dict"], offline_settings)


def test_unknown_place_is_badrequest(offline_settings, monkeypatch):
    # Kill the autocomplete API host so this stays network-free: resolution
    # then falls back to the offline city map, which has no such entry.
    from flight_finder import core
    monkeypatch.setattr(core, "AUTOCOMPLETE_HOST", "http://127.0.0.1:9")
    with pytest.raises(BadRequest, match="couldn't match"):
        run({"origin": "Zzxqwv12x", "destination": "LON"}, offline_settings)
