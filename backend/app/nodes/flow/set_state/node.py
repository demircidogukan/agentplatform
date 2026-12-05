from __future__ import annotations

from typing import Any

from pydantic import Field

from instruction_engine import events

from ....compiler.state import FlowState, apply_updates
from ....schema import Loose, Node, StateUpdate
from ....templating import check_syntax
from ...base import FlowNode, GraphPart, output


class SetStateData(Loose):
    title: str = "Set variables"
    updates: list[StateUpdate] = Field(default_factory=list)


class SetStateNode(FlowNode):
    type = "set_state"
    Data = SetStateData

    def compile(self, b, node: Node) -> GraphPart:
        data = SetStateData.model_validate(node.data)

        async def run(state: FlowState) -> dict[str, Any]:
            current = dict(state.get("vars") or {})
            changed = apply_updates(data.updates, current, b.var_types)
            events.emit("node_output", node=node.id, output=changed)
            return {"vars": {**changed, **output(node.id, changed)}}

        return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))

    def validate(self, v, node_id: str, data: SetStateData) -> None:
        if not data.updates:
            v.warn("Nothing to set", node_id)
        for u in data.updates:
            if u.variable and u.variable not in v.variables:
                v.warn(f"Sets '{u.variable}', which is not declared on State", node_id)
            if u.action == "formula" and (msg := check_syntax(u.value or str(u.input or ""), expression=True)):
                v.err(f"'{u.variable}': {msg}", node_id)


NODE = SetStateNode()
