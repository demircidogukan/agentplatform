"""Model routes and tunables, mirroring Parlant 4's route names.

Every model call in the pipeline names a route; a route resolves to one model on
OpenRouter. Defaults are Parlant 4.0.9's OpenRouter defaults
(parlant/adapters/nlp/openrouter_service.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class Effort(IntEnum):
    MIN = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    MAX = 5


class Weight(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass
class Route:
    model: str
    reasoning: str | None = None  # OpenRouter `reasoning.effort`; None = don't send
    provider: dict[str, Any] | None = None  # OpenRouter provider-routing preferences
    temperature: float | None = None


@dataclass
class ModelRoutes:
    # Writes replies and decides tool calls (Parlant: "react").
    react: Route = field(default_factory=lambda: Route("anthropic/claude-haiku-5.5"))
    # Per-rule 1-5 relevance score when no decision model is set (Parlant: "matching.rank").
    rank: Route = field(
        default_factory=lambda: Route("openai/gpt-oss-20b:nitro", reasoning="low", provider={"sort": "latency"})
    )
    # Batched yes/no decisions over all rules in one request: OpenRouter Decisions API.
    # Set to None to fall back to the per-rule LLM fan-out above.
    decision: str | None = "~typesafe/jev-latest"
    # Tool-call and message review (Parlant: "review.tools" / "review.message").
    review: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="medium"))
    # Session summary above the token threshold (Parlant: "compaction").
    compaction: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="low"))
    # Offline rule enrichment: signals / anti-signals / cross-reference flag (Parlant: "indexing").
    indexing: Route = field(default_factory=lambda: Route("openai/gpt-5.6-terra", reasoning="low"))
    # Fallback preamble when the react model calls a tool without saying anything first.
    # Not a Parlant route (Parlant only uses the react model's own pre-tool text).
    preamble: Route = field(default_factory=lambda: Route("openai/gpt-oss-20b:nitro", reasoning="low", provider={"sort": "latency"}))
    # All recall: rules, tools, glossary (Parlant: "embedding.*").
    embedding: str = "openai/text-embedding-3-small"


@dataclass
class Settings:
    effort: Effort = Effort.MEDIUM
    max_steps: int = 10
    max_review_restarts: int = 2
    max_tools: int = 16
    small_inventory_threshold: int = 5
    # Rule recaller (per-rule logistic regression over embeddings)
    recall_margin: float = 0.5
    logistic_c: float = 2.0
    pin_epsilon: float = 0.9
    # Ranker thresholds
    rank_score_threshold: int = 4
    decision_probability_threshold: float = 0.5
    # Discovered working set
    discovered_high_water: int = 30
    discovered_target: int = 20
    min_customer_messages_between_prunings: int = 10
    # Glossary
    glossary_max_terms: int = 30
    glossary_high_water: int = 40
    glossary_k_per_message: int = 10
    glossary_min_similarity: float = 0.3
    # Preambles: "encourage" (Parlant default for tool progress), "discourage", "passthrough"
    preamble_mode: str = "encourage"
    preamble_interval_seconds: float = 15.0
    # If the react model calls tools without any text, generate one sentence with the
    # `preamble` route so something is always shown before tools run.
    preamble_fallback: bool = True
    # Message review is off unless a matched rule asks for it (rule.message_review).
    message_review: bool = False
    tool_review: bool = False
    # Compaction thresholds by effort (estimated tokens)
    compaction_thresholds: dict[Effort, int] = field(
        default_factory=lambda: {
            Effort.MIN: 24_000,
            Effort.LOW: 24_000,
            Effort.MEDIUM: 32_000,
            Effort.HIGH: 48_000,
            Effort.MAX: 64_000,
        }
    )
    compaction_keep_last_messages: int = 6
