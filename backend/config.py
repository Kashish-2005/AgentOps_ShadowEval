"""
Module: config.py
Project: AgentOps-ShadowEval

This module centralizes application configuration using Pydantic Settings.
"""

from typing import Literal
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings and environment configuration.
    """
    
    # Execution Environment
    APP_ENV: Literal["development", "staging", "production"] = "development"
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    # Persistence
    DB_PATH: str = "./shadoweval.db"
    
    # Agent Logic & Thresholds
    LOOP_THRESHOLD: int = 4
    CONCURRENCY_LIMIT: int = 3
    
    # Monitoring & Security
    PROMETHEUS_ENABLED: bool = True
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]
    APP_VERSION: str = "1.0.0"
    ESTIMATED_COST_PER_TOKEN_USD: float = 0.000002

    # LLM Configuration
    USE_REAL_LLM: bool = False
    HUGGINGFACE_API_KEY: str = ""
    HUGGINGFACE_MODEL: str = "facebook/bart-large-cnn"
    # Model used when the agent loop runs against HuggingFace. Must be an
    # instruction-tuned model that reliably emits JSON for tool calls.
    HUGGINGFACE_AGENT_MODEL: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # ── Real agent loop ────────────────────────────────────────────────────
    # When True, traffic_engine runs a real LLM agent loop (plan → tool call →
    # observe → repeat) instead of selecting tools at random. Requires the
    # chosen provider's API key to be set.
    USE_REAL_AGENT: bool = False
    # Provider: "groq" (fastest, native tool calling) or "huggingface"
    # (prompt-based tool calling fallback).
    LLM_PROVIDER: Literal["groq", "huggingface"] = "groq"
    # Hard stop on the agent loop so a confused model can't spin forever.
    AGENT_MAX_ITERATIONS: int = 6
    # Timeout for each individual provider HTTP call, in seconds.
    AGENT_HTTP_TIMEOUT_SECONDS: int = 20

    # ── LLM-as-judge rubric scoring ───────────────────────────────────────
    # When True AND the agent ran for a given run, the judge scores the
    # trajectory on a 4-dimension rubric. Left off by default so random
    # mode / no-API-key demos don't fire doomed provider calls.
    USE_JUDGE: bool = False
    # Max tokens the judge is allowed to emit. Enough for a JSON object
    # with four dimension scores + a short reasoning string.
    JUDGE_MAX_TOKENS: int = 400
    JUDGE_HTTP_TIMEOUT_SECONDS: int = 20

    # Groq Cloud — free tier at console.groq.com. Native tool calling,
    # OpenAI-compatible endpoint, fastest open-model inference available.
    # Groq rotates its free-tier roster frequently; check `GET /openai/v1/models`
    # with your key if either default below ever returns 404 on startup.
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # ── Dataset-driven leaderboard ────────────────────────────────────────
    # Model roster the /evaluate/dataset endpoint pits against each other on
    # the chosen benchmark. Each entry is "provider:model[:display_name]".
    # Default is three Groq free-tier chat models with a meaningful size
    # spread (120B / 27B / 20B) so the leaderboard shows real deltas.
    # Override via LEADERBOARD_MODELS in .env to add OpenAI / Anthropic etc.
    LEADERBOARD_MODELS: list[str] = [
        "groq:openai/gpt-oss-120b:gpt-oss-120b",
        "groq:qwen/qwen3.8-27b:qwen3-27b",
        "groq:openai/gpt-oss-20b:gpt-oss-20b",
    ]
    # Max samples a single /evaluate/dataset call can run. Bounded to keep
    # free-tier quota safe — 15 samples * 3 models * ~3 calls/run = ~135
    # provider calls per leaderboard pass.
    DATASET_MAX_SAMPLES: int = 25
    # How many samples run in parallel per model. Keep low: the agent loop
    # inside each sample already parallelizes nothing, and provider rate
    # limits bite fast with too many concurrent requests.
    DATASET_CONCURRENCY: int = 2

    ADMIN_API_KEY: str = "change-this-in-production"

    # ── Canary / Regression detection ─────────────────────────────────────
    # Set CANARY_ENABLED=True and configure an interval to have the backend
    # run a baseline evaluation on a schedule and alert when metrics regress.
    CANARY_ENABLED: bool = False
    CANARY_INTERVAL_MINUTES: int = 60
    CANARY_PERSONAS: list[str] = ["power_user"]
    CANARY_WEBHOOK_URL: str = ""
    # Baseline window: compare the fresh canary against the last N runs of
    # that persona.
    CANARY_BASELINE_WINDOW: int = 50
    # Fire a regression alert when efficiency drops below this fraction of
    # the baseline median.
    CANARY_EFFICIENCY_RATIO: float = 0.8
    # Minimum samples required before we trust the baseline. Below this we
    # still record canary runs but suppress regression alerts.
    CANARY_MIN_SAMPLES: int = 10

    # ── OpenTelemetry tracing ─────────────────────────────────────────────
    # When enabled, emits spans for each HTTP request, each persona run, and
    # each tool call. Export goes to an OTLP collector if the endpoint is set,
    # otherwise to stdout in human-readable form (useful for local dev).
    OTEL_ENABLED: bool = False
    OTEL_SERVICE_NAME: str = "shadoweval-backend"
    # Base URL of an OTLP/HTTP collector (e.g. http://localhost:4318). Empty
    # string means "no OTLP exporter — use console if OTEL_ENABLED".
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""
    # Also mirror to the terminal even when OTLP is configured.
    OTEL_CONSOLE_EXPORT: bool = False

    @property
    def is_production(self) -> bool:
        """Returns True if the application is running in production mode."""
        return self.APP_ENV == "production"
    
    # Pydantic Settings Configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached singleton instance of the Settings class.
    """
    return Settings()


# Module-level singleton for non-FastAPI imports
settings = get_settings()