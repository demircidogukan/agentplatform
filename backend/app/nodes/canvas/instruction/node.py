from __future__ import annotations

from typing import Literal

from pydantic import Field

from instruction_engine import Importance, Instruction

from ....schema import Loose, Node
from ....templating import check_syntax
from ...base import CanvasBox

_IMPORTANCE = {"low": Importance.LOW, "normal": Importance.NORMAL, "high": Importance.HIGH}


class InstructionData(Loose):
    title: str = ""
    when: str = ""
    then: str = ""
    importance: Literal["low", "normal", "high"] = "normal"
    priority: int = 0
    trigger_examples: list[str] = Field(default_factory=list)
    non_trigger_examples: list[str] = Field(default_factory=list)


class InstructionBox(CanvasBox):
    type = "instruction"
    Data = InstructionData

    def contribute(self, out, box: Node) -> None:
        d = InstructionData.model_validate(box.data)
        if not (d.when.strip() or d.then.strip()):
            return
        out.by_id[box.id] = Instruction(
            id=box.id, title=d.title or None, when=d.when.strip() or None, then=d.then.strip() or None,
            importance=_IMPORTANCE[d.importance], priority=d.priority,
            trigger_examples=[s for s in d.trigger_examples if s.strip()],
            non_trigger_examples=[s for s in d.non_trigger_examples if s.strip()],
        )

    def validate(self, c, box: Node, data: InstructionData) -> None:
        if not (box.data.get("when") or box.data.get("then")):
            c.warn("Empty instruction: it is ignored", box.id)
        # title / when / then are Jinja, rendered each turn with the variables.
        for label, text in (("Title", data.title), ("When", data.when), ("Then", data.then)):
            if (msg := check_syntax(text)):
                c.err(f"{label}: {msg}", box.id)


NODE = InstructionBox()
