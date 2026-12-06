"""The project document the studio saves and the compiler reads.

A project is a flow (a LangGraph StateGraph drawn on the canvas). Agent nodes carry
their own canvas of behavior boxes (instructions, conditions, tools...).
Node `data` stays a free dict in the document (the frontend owns its shape); each
box type's typed model lives in its own folder (app/nodes/<flow|canvas>/<type>/).
This module keeps the document itself and the types several boxes share.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Loose(BaseModel):
    model_config = ConfigDict(extra="allow")


# ── canvas ────────────────────────────────────────────────────────────────────

class Node(Loose):
    id: str
    type: str
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0, "y": 0})
    data: dict[str, Any] = Field(default_factory=dict)


class Edge(Loose):
    id: str
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class Canvas(Loose):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


# ── models ────────────────────────────────────────────────────────────────────

class ModelProfile(Loose):
    """A model in the studio's shared model list (data/models.json). Every project can
    use it; boxes pick it by id. Keys are stored apart (data/secrets/_models.json)."""

    id: str
    label: str = ""
    # What the model is: "chat" is any LLM, "decision" makes yes/no and routing choices
    # (a decision model such as Jev, or an LLM set aside for that), "embedding" powers search.
    kind: Literal["chat", "decision", "embedding"] = "chat"
    tags: list[str] = Field(default_factory=list)  # free labels shown when picking: "fast", "good quality"…
    provider: Literal["openrouter", "openai_compatible"] = "openrouter"
    model: str
    base_url: str | None = None  # openai_compatible only
    reasoning: Literal["off", "low", "medium", "high"] | None = None
    temperature: float | None = None

    @property
    def decisions_api(self) -> bool:
        """A Jev-style model: answers typed questions on OpenRouter's Decisions API, can't chat."""
        name = self.model.lower()
        return self.kind == "decision" and self.provider == "openrouter" and ("typesafe/" in name or "jev" in name)


class EngineModels(Loose):
    """Models an agent's instruction engine uses besides its reply model.
    Values are ModelProfile ids; empty = the engine's built-in default."""

    relevance: str | None = None
    # Older projects only (a raw model id outside the shared list): ignored, `relevance` covers it.
    batch_relevance: str | None = None
    summarizer: str | None = None
    # Older projects only: instructions no longer get generated examples. Kept, not read.
    enrichment: str | None = None
    progress: str | None = None
    embedding: str | None = None


class Project(Loose):
    id: str
    name: str = "Untitled"
    description: str = ""
    interactive: bool = True  # a conversation with a user; False = one input, one run, a result
    flow: Canvas = Field(default_factory=Canvas)
    updated_at: float = 0.0

    @model_validator(mode="after")
    def _upgrade(self) -> "Project":
        """Projects saved in older shapes are upgraded on load (app/migrations.py)."""
        from .migrations import upgrade_project

        upgrade_project(self)
        return self


# ── state variables ───────────────────────────────────────────────────────────

VarType = Literal["string", "number", "integer", "boolean", "json"]


class Variable(Loose):
    name: str
    type: VarType = "string"
    default: Any = None
    description: str = ""


# Every flow box saves what it produced under this name: {{ state.nodes.<box id> }}.
# Moving a value into a variable is the Set variables box's job.
OUTPUTS = "nodes"
# Built-in variable: what the user said last. State and "Ask the user" write it, boxes only read it.
USER_MESSAGE = "user_message"


# ── shared by several box types ───────────────────────────────────────────────

class ConditionRow(Loose):
    left: str
    op: str
    value: Any = None


class StateUpdate(Loose):
    variable: str
    action: Literal["set", "add", "copy", "formula"] = "set"
    input: Any = None
    value: str = ""  # compiled Jinja expression (the UI fills it)


LINK_KINDS = {"triggers", "requires", "blocks", "overrides"}
