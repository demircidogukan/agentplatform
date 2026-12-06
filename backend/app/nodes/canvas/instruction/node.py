from __future__ import annotations

from typing import Literal

from pydantic import Field

from instruction_engine import Instruction

from ....schema import Loose, Node
from ....templating import check_syntax
from ...base import CanvasBox

class InstructionData(Loose):
    title: str = ""
    when: str = ""
    then: str = ""
    # After a trigger held (`when`, or a condition connected as a trigger): open only for
    # that message, for `keep_turns` more, or for the rest of the conversation.
    keep_open: Literal["turn", "turns", "conversation"] = "turn"
    keep_turns: int = Field(3, ge=1)


class InstructionBox(CanvasBox):
    type = "instruction"
    Data = InstructionData

    def contribute(self, out, box: Node) -> None:
        d = InstructionData.model_validate(box.data)
        # Empty boxes count too: a heading with only sub-sections still gates them.
        out.by_id[box.id] = Instruction(
            id=box.id, title=d.title or None, when=d.when.strip() or None, then=d.then.strip() or None,
            keep_open={"turn": 0, "turns": d.keep_turns, "conversation": None}[d.keep_open],
        )

    def validate(self, c, box: Node, data: InstructionData) -> None:
        connected = any(box.id in (e.source, e.target) for e in c.canvas.edges)
        if not (box.data.get("when") or box.data.get("then") or connected):
            c.warn("Empty instruction: it does nothing", box.id)
        # title / when / then are Jinja, rendered each turn with the variables.
        for label, text in (("Title", data.title), ("When", data.when), ("Then", data.then)):
            if (msg := check_syntax(text)):
                c.err(f"{label}: {msg}", box.id)


NODE = InstructionBox()
