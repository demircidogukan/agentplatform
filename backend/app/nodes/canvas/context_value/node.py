from __future__ import annotations

from typing import Any

from instruction_engine import ContextValue

from ....schema import Loose, Node
from ....templating import base_context, render
from ...base import CanvasBox


class ContextValueData(Loose):
    title: str = ""
    name: str
    value: str = ""  # Jinja, rendered each turn
    description: str = ""


def _context_value(cv: ContextValueData) -> ContextValue:
    def value(ctx: Any) -> str:
        return render(cv.value, base_context(ctx.vars))

    return ContextValue(name=cv.name, value=value, description=cv.description or None)


class ContextValueBox(CanvasBox):
    type = "context_value"
    Data = ContextValueData

    def contribute(self, out, box: Node) -> None:
        d = ContextValueData.model_validate(box.data)
        if d.name.strip():
            out.out.context_values.append(_context_value(d))


NODE = ContextValueBox()
