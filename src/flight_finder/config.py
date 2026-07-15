"""Runtime configuration, injected via environment variables or a Settings object.

Field names map to upper-cased env vars (``TRAVELPAYOUTS_TOKEN``,
``NEBIUS_ENDPOINT_URL``, ...). Nothing here is required: with no env vars at
all the agent runs fully offline — simulated pricing, heuristic free-text
parsing, no network, no keys. An orchestrator (e.g. Tripper) either sets env
vars in the runtime or passes ``Settings(...)`` straight into ``run()``.
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                                      extra="ignore")

    # --- pricing backend ---
    # "auto" picks travelpayouts when a token is set, else the offline
    # simulated engine. "none" disables pricing entirely (the response then
    # carries manual verify_links only — nothing invented).
    pricing_backend: Literal["auto", "travelpayouts", "mock", "none"] = "auto"
    travelpayouts_token: str = ""
    travelpayouts_host: str = "https://api.travelpayouts.com"

    # --- LLM backend (used ONLY for free-text `request` extraction; a
    # structured origin/destination request never touches any LLM) ---
    # "auto" picks endpoint when NEBIUS_ENDPOINT_URL is set, else ollama when
    # OLLAMA_HOST_URL is set, else the offline heuristic (regex) extractor.
    llm_backend: Literal["auto", "endpoint", "ollama", "heuristic"] = "auto"

    # Nebius Serverless AI endpoint (Ollama REST behind a bearer token).
    nebius_endpoint_url: str = ""
    nebius_endpoint_token: str = ""
    # Setting the id enables the auto-start/auto-stop lifecycle (needs the
    # Nebius CLI); leave empty to just call an already-running endpoint.
    nebius_endpoint_id: str = ""
    nebius_llm_model: str = ""      # blank = ollama_model

    # Plain Ollama server (your own machine or elsewhere).
    ollama_host_url: str = ""       # e.g. http://localhost:11434
    ollama_model: str = "llama3.2:3b"

    def resolved_pricing_backend(self) -> str:
        if self.pricing_backend == "auto":
            return "travelpayouts" if self.travelpayouts_token else "mock"
        return self.pricing_backend

    def resolved_llm_backend(self) -> str:
        if self.llm_backend == "auto":
            if self.nebius_endpoint_url:
                return "endpoint"
            if self.ollama_host_url:
                return "ollama"
            return "heuristic"
        return self.llm_backend
