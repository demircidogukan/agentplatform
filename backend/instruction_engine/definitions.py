"""The behavior model: instructions and links between them."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal

# An instruction's title / when / then may be a template over the conversation's
# variables (the host picks the language: TextRenderer gets the text and the variables).
# The middleware binds the turn's variables around its work, so `render()` and
# `one_line()` show the current text; outside that (caches) they show the template as written, which stays the same from turn to turn.
TextRenderer = Callable[[str, dict[str, Any]], str]
_FILL: ContextVar[Callable[[str], str] | None] = ContextVar("instruction_text", default=None)


@contextmanager
def filled_with(renderer: TextRenderer | None, variables: dict[str, Any]) -> Iterator[None]:
    """Within the block, instruction texts are rendered with these variables."""
    if renderer is None:
        yield
        return
    token = _FILL.set(lambda text: renderer(text, variables))
    try:
        yield
    finally:
        _FILL.reset(token)


def fill(text: str | None) -> str | None:
    """The text as the current turn sees it (a broken template stays as written)."""
    fn = _FILL.get()
    if fn is None or not text:
        return text
    try:
        return fn(text)
    except Exception:
        return text


@dataclass(frozen=True)
class Similarity:
    """True when the last user message is close enough to one of the examples
    (cosine similarity of their embeddings)."""

    examples: tuple[str, ...]
    threshold: float = 0.5


@dataclass
class Instruction:
    """"When <when>, <then>". Either part may be empty: an instruction with only
    `when` is a condition other instructions can require.

    Triggers open it: its own `when` (the AI judges it) or any instruction of `any_of`
    being in play. One is enough; with none it is open by itself. `requires` links must
    hold on top of that."""

    id: str
    when: str | None = None
    then: str | None = None
    title: str | None = None
    # Other instructions (conditions) that trigger this one while they are in play.
    any_of: list[str] = field(default_factory=list)
    # After a trigger held, stay open for this many further user messages
    # (0 = only the message that triggered it, None = the rest of the conversation).
    keep_open: int | None = 0
    # Tools this instruction enables. When it is selected, these tools are offered
    # first and described next to it.
    tools: list[str] = field(default_factory=list)
    # Check relevance again after any of these tools ran in the turn (an instruction
    # that depends on a tool's result).
    recheck_after_tools: list[str] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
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
        title, when, then = fill(self.title), fill(self.when), fill(self.then)
        parts = []
        if title:
            parts.append(f"# {title}")
        if when:
            parts.append(f"When: {when}")
        if then:
            parts.append(then)
        return "\n\n".join(parts)

    def one_line(self) -> str:
        when, then = fill(self.when), fill(self.then)
        cond = f"WHEN {when} " if when else ""
        act = f"THEN {then}" if then else ""
        return f"{cond}{act}".strip()


LinkKind = Literal["triggers", "requires", "blocks", "overrides"]


@dataclass(frozen=True)
class Link:
    """source → target.

    - triggers:  source selected ⇒ target selected too
    - requires:  source is in play only while target is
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
    # "predicate" | "similarity" | "llm" | "batch" | "condition" | "tool" | "triggered"
    source: str = ""
