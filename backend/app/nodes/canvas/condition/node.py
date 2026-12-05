"""A condition in "expression" mode is evaluated in code over the variables (no model
call); in "ai" mode the engine asks a model whether the situation holds; in
"similarity" mode the user's message is compared with example messages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from instruction_engine import Instruction, Similarity

from ....schema import Loose, Node
from ....templating import base_context, check_syntax, evaluate
from ...base import CanvasBox


class ConditionData(Loose):
    title: str = ""
    mode: Literal["expression", "ai", "similarity"] = "expression"
    expression: str = ""  # Jinja boolean over state (the UI compiles rows into it)
    condition: str = ""  # ai mode: the situation in plain words (Jinja, rendered each turn)
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode


def _predicate(expression: str):
    def check(ctx: Any) -> bool:
        return bool(evaluate(expression, base_context(ctx.vars)))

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
        elif not (b.data.get("condition") or "").strip():
            c.err("Describe the situation the AI should look for", b.id)
        elif (msg := check_syntax(b.data.get("condition") or "")):
            c.err(msg, b.id)
        if not any(e.source == b.id or e.target == b.id for e in c.canvas.edges):
            c.warn("Condition is not connected to anything", b.id)


NODE = ConditionBox()
