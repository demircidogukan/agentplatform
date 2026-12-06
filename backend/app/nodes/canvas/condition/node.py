"""A condition in "expression" mode is evaluated in code over the variables (no model
call); in "ai" mode the engine asks a model whether the situation holds; in
"similarity" mode the user's message is compared with example messages; in "mention"
mode (code) the user's message must contain one of the words."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import Field

from instruction_engine import Instruction, Similarity

from ....schema import Loose, Node
from ....templating import base_context, check_syntax, evaluate
from ...base import CanvasBox


class ConditionData(Loose):
    title: str = ""
    mode: Literal["expression", "ai", "similarity", "mention"] = "expression"
    expression: str = ""  # Jinja boolean over state (the UI compiles rows into it)
    condition: str = ""  # ai mode: the situation in plain words (Jinja, rendered each turn)
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode
    words: list[str] = Field(default_factory=list)  # mention mode: words or phrases, any one is enough


def _tokens(text: str) -> list[str]:
    # One spelling for the Turkish i / ı / İ / I, then lower case.
    return re.findall(r"\w+", text.replace("İ", "i").replace("I", "i").casefold().replace("ı", "i"))


def mentions(text: str, words: list[str]) -> str | None:
    """The first of `words` that `text` contains as whole words. The last word may carry a
    suffix ("kart" also finds "kartım") when it has at least three letters. No fuzzy or
    meaning-based matching."""
    said = _tokens(text)
    for word in words:
        want = _tokens(word)
        for at in range(len(said) - len(want) + 1) if want else ():
            *head, last = said[at:at + len(want)]
            if head == want[:-1] and (last == want[-1] or (len(want[-1]) >= 3 and last.startswith(want[-1]))):
                return word
    return None


def _predicate(expression: str):
    def check(ctx: Any) -> bool:
        return bool(evaluate(expression, base_context(ctx.vars)))

    return check


def _mentioned(words: list[str]):
    def check(ctx: Any) -> bool:
        return mentions(ctx.said(), words) is not None

    return check


class ConditionBox(CanvasBox):
    type = "condition"
    Data = ConditionData

    def contribute(self, out, box: Node) -> None:
        d = ConditionData.model_validate(box.data)
        if d.mode == "expression":
            out.by_id[box.id] = Instruction(id=box.id, title=d.title or None, when=d.title or d.expression,
                                            predicate=_predicate(d.expression or "true"))
        elif d.mode == "similarity":
            examples = tuple(s.strip() for s in d.examples if s.strip())
            if examples:
                out.by_id[box.id] = Instruction(id=box.id, title=d.title or None,
                                                when=d.title or f"the user says something like: {examples[0]}",
                                                similar=Similarity(examples, d.threshold))
        elif d.mode == "mention":
            words = [s.strip() for s in d.words if s.strip()]
            if words:
                out.by_id[box.id] = Instruction(id=box.id, title=d.title or None,
                                                when=d.title or f"the user mentions {', '.join(words)}",
                                                predicate=_mentioned(words))
        elif d.condition.strip():
            out.by_id[box.id] = Instruction(id=box.id, title=d.title or None, when=d.condition.strip())

    def validate(self, c, box: Node, data: ConditionData) -> None:
        b = box
        if b.data.get("mode", "expression") == "expression":
            if (msg := check_syntax(b.data.get("expression", ""), expression=True)):
                c.err(msg, b.id)
        elif b.data.get("mode") == "similarity":
            if not any(str(s).strip() for s in b.data.get("examples") or []):
                c.err("Add at least one example message", b.id)
        elif b.data.get("mode") == "mention":
            if not any(str(s).strip() for s in b.data.get("words") or []):
                c.err("Add at least one word", b.id)
        elif not (b.data.get("condition") or "").strip():
            c.err("Describe the situation the AI should look for", b.id)
        elif (msg := check_syntax(b.data.get("condition") or "")):
            c.err(msg, b.id)
        if not any(e.source == b.id or e.target == b.id for e in c.canvas.edges):
            c.warn("Condition is not connected to anything", b.id)


NODE = ConditionBox()
