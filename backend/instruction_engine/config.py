"""Model routes and tunables.

Every model call in the pipeline names a route; a route resolves to one model on an
OpenAI-compatible endpoint (OpenRouter by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class ReasoningLevel(IntEnum):
    """How much work a turn gets: which instructions get an LLM relevance check,
    whether checks run, how long the history may grow before it is summarized."""

    MIN = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    MAX = 5


class Importance(IntEnum):
    """LOW instructions are always in the prompt and never selected; HIGH ones get
    an LLM relevance check even at lower reasoning levels."""

    LOW = 1
    NORMAL = 2
    HIGH = 3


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
    # Checks a tool call / a draft reply against the instructions before it goes out.
    checker: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="medium"))
    # Summarizes a long conversation.
    summarizer: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="low"))
    # Offline: writes trigger / non-trigger examples for each instruction.
    enrichment: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="low"))
    # One sentence shown before tools run when the reply model wrote none.
    progress: Route = field(
        default_factory=lambda: Route("openai/gpt-oss-20b:nitro", reasoning="low", provider={"sort": "latency"})
    )
    # Embeddings for the semantic prefilter, tool scoring and glossary.
    embedding: Route = field(default_factory=lambda: Route("openai/text-embedding-3-small"))


@dataclass
class Settings:
    reasoning_level: ReasoningLevel = ReasoningLevel.MEDIUM
    max_steps: int = 10
    max_check_retries: int = 2
    # A turn that never reaches after_agent (it failed or was cancelled) is dropped from
    # memory once it is this old.
    turn_ttl_seconds: float = 3600.0
    # 0 = offer every tool; otherwise the best N (instruction tools first, then by score).
    max_tools: int = 0
    # With this many instructions or fewer, all of them are always in play (no selection work).
    small_inventory_threshold: int = 5
    # Semantic prefilter (per-instruction logistic regression over embeddings)
    prefilter_margin: float = 0.5
    logistic_c: float = 2.0
    always_example_similarity: float = 0.9
    # Relevance thresholds
    relevance_score_threshold: int = 4
    batch_probability_threshold: float = 0.5
    # Active set: instructions kept in play for the session
    active_set_high_water: int = 30
    active_set_target: int = 20
    min_user_messages_between_prunings: int = 10
    # Glossary
    glossary_max_terms: int = 30
    glossary_high_water: int = 40
    glossary_k_per_message: int = 10
    glossary_min_similarity: float = 0.3
    # Progress messages before tools: "encourage", "discourage", "passthrough"
    progress_mode: str = "encourage"
    progress_interval_seconds: float = 15.0
    # If the reply model calls tools without any text, write one sentence with the
    # `progress` route so something is always shown before tools run.
    progress_fallback: bool = True
    # Checks are off unless a selected instruction asks for them.
    check_reply: bool = False
    check_tool_calls: bool = False
    # History summary thresholds by reasoning level (estimated tokens)
    summary_thresholds: dict[ReasoningLevel, int] = field(
        default_factory=lambda: {
            ReasoningLevel.MIN: 24_000,
            ReasoningLevel.LOW: 24_000,
            ReasoningLevel.MEDIUM: 32_000,
            ReasoningLevel.HIGH: 48_000,
            ReasoningLevel.MAX: 64_000,
        }
    )
    summary_keep_last_messages: int = 6
