from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import Field

from instruction_engine import text_of

from ....compiler.state import FlowState
from ....schema import EXIT_REASON, OUTPUTS, SECTIONS, USER_MESSAGE, Loose, Node, Variable
from ....templating import coerce
from ...base import FlowNode, GraphPart, output

IDENT_HELP = "must be letters, digits and _"


class StateData(Loose):
    title: str = "State"
    variables: list[Variable] = Field(default_factory=list)


class StateNode(FlowNode):
    type = "state"
    Data = StateData

    def compile(self, b, node: Node) -> GraphPart:
        data = b.state_data

        async def run(state: FlowState) -> dict[str, Any]:
            current = state.get("vars") or {}
            defaults = {v.name: coerce(v.default, v.type) for v in data.variables if v.name not in current}
            messages = state.get("messages") or []
            said = text_of(messages[-1]) if messages and isinstance(messages[-1], HumanMessage) else ""
            return {"vars": {**defaults, USER_MESSAGE: said, **output(node.id, said)}}

        return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))

    def declare_variables(self, v, node_id: str, data: StateData) -> set[str]:
        """The declared variable names; checked first, the other boxes' checks use them."""
        from ....compiler.validate import IDENT

        names: set[str] = set()
        for var in data.variables:
            if not IDENT.match(var.name or ""):
                v.err(f"Variable name '{var.name}' {IDENT_HELP}", node_id)
            if var.name == OUTPUTS:
                v.err(f"'{OUTPUTS}' is taken: box outputs are saved there", node_id)
            if var.name == USER_MESSAGE:
                v.err(f"'{USER_MESSAGE}' is taken: it always holds what the user said last", node_id)
            if var.name == SECTIONS:
                v.err(f"'{SECTIONS}' is taken: it counts how often each agent section was selected", node_id)
            if var.name == EXIT_REASON:
                v.err(f"'{EXIT_REASON}' is taken: it says why an agent left from its Select dot", node_id)
            if var.name in names:
                v.err(f"Variable '{var.name}' is declared twice", node_id)
            names.add(var.name)
        return names


NODE = StateNode()
