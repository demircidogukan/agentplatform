"""The behavior model: instructions, links between them, glossary terms, context values."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from .config import Importance, ReasoningLevel

ALWAYS_PREFIX = "[always]"


@dataclass(frozen=True)
class Similarity:
    """True when the last user message is close enough to one of the examples
    (cosine similarity of their embeddings)."""

    examples: tuple[str, ...]
    threshold: float = 0.5


@dataclass
class Instruction:
    """"When <when>, <then>". Either part may be empty: an instruction with only
    `when` is a condition other instructions can require."""

    id: str
    when: str | None = None
    then: str | None = None
    title: str | None = None
    importance: Importance = Importance.NORMAL
    # Among selected instructions only the highest priority ones apply this turn.
    priority: int = 0
    # Tools this instruction enables. When it is selected, these tools are offered
    # first and described next to it.
    tools: list[str] = field(default_factory=list)
    # Check relevance again after any of these tools ran in the turn (an instruction
    # that depends on a tool's result).
    recheck_after_tools: list[str] = field(default_factory=list)
    # Example user messages that should / should not trigger it. Written by
    # enrichment when empty. Prefix "[always]" = a message that must trigger it.
    trigger_examples: list[str] = field(default_factory=list)
    non_trigger_examples: list[str] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
    reasoning_level: ReasoningLevel | None = None  # raises the turn's level when selected
    check_reply: bool = False
    check_tool_calls: bool = False
    refers_to_other_instructions: bool | None = None  # filled by enrichment
    # Deterministic selection: gets the TurnContext, returns True/False.
    # Authoritative when present (no model is asked).
    predicate: Callable[[Any], bool] | None = None
    # Selection by embedding similarity. Like a predicate, it decides alone.
    similar: Similarity | None = None
    enabled: bool = True

    @property
    def exact(self) -> bool:
        """Decided by its own rule (predicate or similarity), never by the AI."""
        return self.predicate is not None or self.similar is not None

    def __hash__(self) -> int:
        return hash(self.id)

    def render(self) -> str:
        parts = []
        if self.title:
            parts.append(f"# {self.title}")
        if self.when:
            parts.append(f"When: {self.when}")
        if self.then:
            parts.append(self.then)
        return "\n\n".join(parts)

    def one_line(self) -> str:
        cond = f"WHEN {self.when} " if self.when else ""
        act = f"THEN {self.then}" if self.then else ""
        return f"{cond}{act}".strip()


@dataclass
class GlossaryTerm:
    id: str
    name: str
    description: str
    synonyms: list[str] = field(default_factory=list)

    def render(self) -> str:
        syn = f" (synonyms: {', '.join(self.synonyms)})" if self.synonyms else ""
        return f"- {self.name}{syn}: {self.description}"


@dataclass
class ContextValue:
    """A value rendered into the system prompt. `value` may be a callable that
    receives the TurnContext and returns the current value."""

    name: str
    value: Any
    description: str | None = None


LinkKind = Literal["triggers", "requires", "blocks", "overrides"]


@dataclass(frozen=True)
class Link:
    """source → target.

    - triggers:  source selected ⇒ target selected too
    - requires:  source only stays selected while target is in play (selected or in the active set)
    - blocks:    source selected ⇒ target ignored entirely this turn (and its tools withdrawn)
    - overrides: both selected ⇒ target is set aside ("do not apply this turn")
    """

    kind: LinkKind
    source: str
    target: str


@dataclass
class Evaluation:
    instruction: Instruction
    relevant: bool
    score: float = 0.0
    reasoning: str = ""
    # "predicate" | "llm" | "batch" | "semantic" | "always" | "tool" | "triggered" | "active:<how>"
    source: str = ""
