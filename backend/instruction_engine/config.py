"""Model routes and tunables.

Every model call in the pipeline names a route; a route resolves to one model on an
OpenAI-compatible endpoint (OpenRouter by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


OPENROUTER_URL = "https://openrouter.ai/api/v1"


@dataclass
class Route:
    model: str
    reasoning: str | None = None  # `reasoning.effort` sent to the provider; None = don't send
    provider: dict[str, Any] | None = None  # OpenRouter provider-routing preferences
    temperature: float | None = None
    # OpenAI-compatible endpoint; None = the client's default (OpenRouter).
    base_url: str | None = None
    api_key: str | None = None


@dataclass
class ModelRoutes:
    # Writes replies and decides tool calls.
    reply: Route = field(default_factory=lambda: Route("anthropic/claude-haiku-5.5"))
    # Per-instruction 1-5 relevance score, used when no batch model is set.
    relevance: Route = field(
        default_factory=lambda: Route("openai/gpt-oss-20b:nitro", reasoning="low", provider={"sort": "latency"})
    )
    # Yes/no relevance for all instructions in one request (OpenRouter Decisions API).
    # None = fall back to the per-instruction fan-out above.
    batch_relevance: str | None = "~typesafe/jev-latest"
    batch_relevance_key: str | None = None  # None = the client's key
    # One sentence shown before tools run when the reply model wrote none.
    progress: Route = field(
        default_factory=lambda: Route("openai/gpt-oss-20b:nitro", reasoning="low", provider={"sort": "latency"})
    )
    # Embeddings for similarity checks.
    embedding: Route = field(default_factory=lambda: Route("openai/text-embedding-3-small"))


@dataclass
class Settings:
    max_steps: int = 10
    # A turn that never reaches after_agent (it failed or was cancelled) is dropped from
    # memory once it is this old.
    turn_ttl_seconds: float = 3600.0
    # Relevance thresholds
    relevance_score_threshold: int = 4
    batch_probability_threshold: float = 0.5
    # Progress messages before tools: "encourage", "discourage", "passthrough"
    progress_mode: str = "encourage"
    progress_interval_seconds: float = 15.0
    # If the reply model calls tools without any text, write one sentence with the
    # `progress` route so something is always shown before tools run.
    progress_fallback: bool = True
