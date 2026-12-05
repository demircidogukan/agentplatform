from __future__ import annotations

from typing import Literal

from pydantic import Field

from instruction_engine import Importance, Instruction

from ....schema import Loose, Node
from ...base import CanvasBox

_IMPORTANCE = {"low": Importance.LOW, "normal": Importance.NORMAL, "high": Importance.HIGH}


class InstructionData(Loose):
    title: str = ""
    when: str = ""
    then: str = ""
    importance: Literal["low", "normal", "high"] = "normal"
    priority: int = 0
    check_reply: bool = False
    check_tool_calls: bool = False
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
            check_reply=d.check_reply, check_tool_calls=d.check_tool_calls,
            trigger_examples=[s for s in d.trigger_examples if s.strip()],
            non_trigger_examples=[s for s in d.non_trigger_examples if s.strip()],
        )

    def validate(self, c, box: Node, data: InstructionData) -> None:
        if not (box.data.get("when") or box.data.get("then")):
            c.warn("Empty instruction: it is ignored", box.id)


NODE = InstructionBox()
