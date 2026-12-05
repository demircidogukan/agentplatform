"""The behavioral model: rules, glossary terms, context variables, relationships."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from .config import Effort, Weight


@dataclass
class Rule:
    """A Parlant guideline: "when <condition>, do <content>"."""

    id: str
    condition: str | None = None
    content: str | None = None
    title: str | None = None
    weight: Weight = Weight.MEDIUM
    priority: int = 0
    # Tools this rule enables. When the rule matches the turn, these tools are
    # offered first and described next to the rule.
    tools: list[str] = field(default_factory=list)
    # Re-rank this rule after any of these tools ran in the turn (Parlant's
    # REEVALUATION relationship: a rule gated on a tool's result).
    reevaluate_after_tools: list[str] = field(default_factory=list)
    # Example customer messages that should / should not trigger the rule.
    # Filled by indexing when empty. Prefix "[__pin__]" = must-fire exemplar.
    signals: list[str] = field(default_factory=list)
    anti_signals: list[str] = field(default_factory=list)
    labels: set[str] = field(default_factory=set)
    effort: Effort | None = None  # raises the turn's effort when matched
    message_review: bool = False
    tool_review: bool = False
    references_other_policies: bool | None = None  # filled by indexing
    # Deterministic matcher (Parlant's code evaluator). Gets the TurnContext,
    # returns True/False. Authoritative when present.
    matcher: Callable[[Any], bool] | None = None
    enabled: bool = True

    def __hash__(self) -> int:
        return hash(self.id)

    def render(self) -> str:
        parts = []
        if self.title:
            parts.append(f"# {self.title}")
        if self.condition:
            parts.append(f"Condition: {self.condition}")
        if self.content:
            parts.append(self.content)
        return "\n\n".join(parts)

    def one_line(self) -> str:
        cond = f"WHEN {self.condition} " if self.condition else ""
        act = f"THEN {self.content}" if self.content else ""
        return f"{cond}{act}".strip()


@dataclass
class Term:
    id: str
    name: str
    description: str
    synonyms: list[str] = field(default_factory=list)

    def render(self) -> str:
        syn = f" (synonyms: {', '.join(self.synonyms)})" if self.synonyms else ""
        return f"- {self.name}{syn}: {self.description}"


@dataclass
class ContextVariable:
    """A value rendered into the system prompt. `value` may be a callable that
    receives the LangGraph runtime context and returns the current value (Parlant
    loads these through tools with a freshness rule)."""

    name: str
    value: Any
    description: str | None = None


RelationKind = Literal["entailment", "dependency", "exclusion", "priority"]


@dataclass(frozen=True)
class Relationship:
    """source → target.

    - entailment: source matched ⇒ target matched too
    - dependency: source only stays matched if target is active (matched or discovered)
    - exclusion: source matched ⇒ target ignored entirely this turn
    - priority: both matched ⇒ target is deprioritized ("do not apply this turn")
    """

    kind: RelationKind
    source: str
    target: str


@dataclass
class Evaluation:
    rule: Rule
    relevant: bool
    score: float = 0.0
    reasoning: str = ""
    source: str = ""  # "code" | "rank" | "decision" | "recall" | "admit" | "tool" | "entailed"
