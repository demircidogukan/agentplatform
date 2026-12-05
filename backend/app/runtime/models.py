"""The shared model list → LangChain chat models and instruction-engine routes.

Boxes name a model by id: Agent (reply model + one per engine role), LLM call,
Router (AI mode), knowledge bases (embedding model), tests (tester / judge).
"""

from __future__ import annotations

import os
from typing import Any

from instruction_engine import OPENROUTER_URL, LLMClient, ModelRoutes, Route, build_chat_model

from .. import storage
from ..schema import EngineModels, ModelProfile

# "off" asks for the least reasoning the model allows.
_REASONING = {"off": "minimal", "low": "low", "medium": "medium", "high": "high"}

ENGINE_ROLES = ("relevance", "summarizer", "enrichment", "progress", "embedding")

# Which model kinds fit each use. An LLM ("chat") can also decide.
CONVERSATION = ("chat",)
DECISION = ("decision", "chat")
EMBEDDING = ("embedding",)
ROLE_KINDS = {"relevance": DECISION, "summarizer": CONVERSATION,
              "enrichment": CONVERSATION, "progress": CONVERSATION, "embedding": EMBEDDING}
# Roles that may run a yes/no-only Decisions API model (see ModelProfile.decisions_api).
DECISIONS_API_ROLES = ("relevance",)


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

    def engine_client(self, reply_model: str | None, engine: EngineModels, what: str = "The agent") -> LLMClient:
        """One client per agent: its reply model plus a model for every engine role. All of
        them come from the shared list; there are no hidden defaults."""
        reply = self.route(reply_model, what)

        def pick(role: str) -> Route:
            return self.route(getattr(engine, role), f"{what}, {role} model")

        # The relevance decision model: a Decisions model judges all instructions in one
        # request, an LLM judges them one by one.
        chosen = pick("relevance")
        if self.get(engine.relevance).decisions_api:
            # Reasoning level "max" judges one by one, which a Decisions model can't do.
            relevance, batch, batch_key = reply, chosen.model, chosen.api_key
        else:
            relevance, batch, batch_key = chosen, None, None

        routes = ModelRoutes(
            reply=reply,
            relevance=relevance,
            batch_relevance=batch,
            batch_relevance_key=batch_key,
            summarizer=pick("summarizer"),
            enrichment=pick("enrichment"),
            progress=pick("progress"),
            embedding=pick("embedding"),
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
    return build_chat_model(route, stream_usage=True)
