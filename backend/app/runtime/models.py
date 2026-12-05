"""The shared model list → LangChain chat models and instruction-engine routes.

Boxes name a model by id: Agent (reply model + one per engine role), LLM call,
Router (AI mode), knowledge bases (embedding model), tests (tester / judge).
"""

from __future__ import annotations

import os
from typing import Any

from instruction_engine import ModelRoutes, Route
from instruction_engine.config import OPENROUTER_URL
from instruction_engine.llm_client import LLMClient

from .. import storage
from ..schema import EngineModels, ModelProfile

# "off" asks for the least reasoning the model allows.
_REASONING = {"off": "minimal", "low": "low", "medium": "medium", "high": "high"}

ENGINE_ROLES = ("relevance", "checker", "summarizer", "enrichment", "progress", "embedding")

# Which model kinds fit each use. An LLM ("chat") can also decide.
CONVERSATION = ("chat",)
DECISION = ("decision", "chat")
EMBEDDING = ("embedding",)
ROLE_KINDS = {"relevance": DECISION, "checker": DECISION, "summarizer": CONVERSATION,
              "enrichment": CONVERSATION, "progress": CONVERSATION, "embedding": EMBEDDING}


class ModelError(ValueError):
    pass


class Models:
    """A snapshot of the shared model list and its keys."""

    def __init__(self, profiles: list[ModelProfile] | None = None, secrets: dict[str, str] | None = None) -> None:
        self.profiles = {p.id: p for p in (storage.load_models() if profiles is None else profiles)}
        self.secrets = storage.load_model_secrets() if secrets is None else secrets

    def get(self, model_id: str | None, what: str = "This box") -> ModelProfile:
        if not model_id:
            raise ModelError(f"{what} has no model: pick one")
        if model_id not in self.profiles:
            raise ModelError(f"{what}: the chosen model was removed from ⚙ Models, pick another")
        return self.profiles[model_id]

    def route(self, model_id: str | None, what: str = "This box") -> Route:
        return route_for(self.get(model_id, what), self.secrets)

    def chat(self, model_id: str | None, what: str = "This box") -> Any:
        profile = self.get(model_id, what)
        if profile.decisions_api:
            raise ModelError(f"{what}: '{profile.model}' only makes decisions, it can't write text")
        return chat_model(self.route(model_id, what))

    def decision_client(self, model_id: str, what: str = "This box") -> LLMClient:
        """For a Decisions API model (see ModelProfile.decisions_api)."""
        route = self.route(model_id, what)
        return LLMClient(ModelRoutes(batch_relevance=route.model, batch_relevance_key=route.api_key))

    def embedding_client(self, model_id: str | None, what: str = "This box") -> LLMClient:
        route = self.route(model_id, what)
        return LLMClient(ModelRoutes(embedding=route))

    def engine_client(self, reply_model: str | None, engine: EngineModels) -> LLMClient:
        """One client per agent: its reply model plus the engine roles it picked."""
        defaults = ModelRoutes()

        def pick(model_id: str | None, fallback: Route) -> Route:
            return self.route(model_id) if model_id else fallback

        # The relevance decision model: a Decisions model judges all instructions in one
        # request, an LLM judges them one by one.
        relevance, batch, batch_key = defaults.relevance, defaults.batch_relevance, None
        if engine.batch_relevance is not None:
            batch = engine.batch_relevance or None
        if engine.relevance:
            chosen = self.route(engine.relevance)
            if self.get(engine.relevance).decisions_api:
                batch, batch_key = chosen.model, chosen.api_key
            else:
                relevance, batch = chosen, None

        routes = ModelRoutes(
            reply=self.route(reply_model, "The agent") if reply_model else defaults.reply,
            relevance=relevance,
            batch_relevance=batch,
            batch_relevance_key=batch_key,
            checker=pick(engine.checker, defaults.checker),
            summarizer=pick(engine.summarizer, defaults.summarizer),
            enrichment=pick(engine.enrichment, defaults.enrichment),
            progress=pick(engine.progress, defaults.progress),
            embedding=pick(engine.embedding, defaults.embedding),
        )
        return LLMClient(routes, api_key=os.environ.get("OPENROUTER_API_KEY"))


def route_for(profile: ModelProfile, secrets: dict[str, str]) -> Route:
    if profile.provider == "openrouter":
        base_url = OPENROUTER_URL
        key = secrets.get(profile.id) or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ModelError(f"Model '{profile.model}' needs an OpenRouter key")
    else:
        if not profile.base_url:
            raise ModelError(f"Model '{profile.model}' needs a server address")
        base_url = profile.base_url
        key = secrets.get(profile.id)
    return Route(
        model=profile.model,
        reasoning=_REASONING.get(profile.reasoning) if profile.reasoning else None,
        temperature=profile.temperature,
        base_url=base_url,
        api_key=key,
    )


def chat_model(route: Route) -> Any:
    from langchain_openai import ChatOpenAI

    extra: dict[str, Any] = {}
    if "openrouter.ai" in (route.base_url or ""):
        extra["usage"] = {"include": True}
    if route.reasoning:
        extra["reasoning"] = {"effort": route.reasoning}
    kwargs: dict[str, Any] = {}
    if route.temperature is not None:
        kwargs["temperature"] = route.temperature
    return ChatOpenAI(model=route.model, base_url=route.base_url, api_key=route.api_key or "none",
                      extra_body=extra or None, stream_usage=True, **kwargs)


def builtin_defaults() -> dict[str, str]:
    """What an engine role uses when the agent leaves it empty (shown in the studio)."""
    d = ModelRoutes()
    out = {r: getattr(d, r).model for r in ENGINE_ROLES}
    out["relevance"] = d.batch_relevance or out["relevance"]  # what decides at normal reasoning levels
    return out
