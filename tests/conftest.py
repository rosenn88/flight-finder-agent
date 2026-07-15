"""Shared fixtures. The offline suite must pass with zero secrets and zero
network — Tripper runs it as a submodule-bump gate via `pytest -m "not e2e"`.
"""

import pytest

from flight_finder.config import Settings


@pytest.fixture
def offline_settings() -> Settings:
    """Hermetic settings: ignore any developer .env / env vars and force the
    keyless offline backends (simulated pricing, heuristic extractor)."""
    return Settings(
        _env_file=None,
        pricing_backend="mock",
        llm_backend="heuristic",
        travelpayouts_token="",
        nebius_endpoint_url="",
        nebius_endpoint_token="",
        nebius_endpoint_id="",
        ollama_host_url="",
    )
