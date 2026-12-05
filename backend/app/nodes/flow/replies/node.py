from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from pydantic import Field

from instruction_engine import events

from ....compiler.state import FlowState
from ....schema import Loose, Node
from ....templating import base_context, check_syntax, render
from ...base import ROW, FlowNode, GraphPart, output


class ReplyRow(Loose):
    id: str  # the target handle connections arrive on
    label: str = ""
    text: str = ""  # Jinja


class RepliesData(Loose):
    title: str = "Replies"
    replies: list[ReplyRow] = Field(default_factory=list)


class RepliesNode(FlowNode):
    """One graph node per row, so each incoming connection gets its own text."""

    type = "replies"
    speaks = "Replies"
    ends_turn = "Replies"
    Data = RepliesData

    def target(self, node_id: str, handle: str | None) -> str:
        return f"{node_id}{ROW}{handle}"

    def compile(self, b, node: Node) -> GraphPart:
        rows = RepliesData.model_validate(node.data).replies
        names = [f"{node.id}{ROW}{row.id}" for row in rows]
        return GraphPart([(name, _reply(node.id, row.text), None) for name, row in zip(names, rows)],
                         names, b.next_of(node.id))

    def validate(self, v, node_id: str, data: RepliesData) -> None:
        from ....compiler.validate import NODE_ID

        rows = [r.id for r in data.replies]
        if not rows:
            v.err("Add at least one reply", node_id)
        if len(set(rows)) != len(rows):
            v.err("Two replies share an id", node_id)
        incoming = [e.targetHandle for e in v.project.flow.edges if e.target == node_id]
        if any(h not in rows for h in incoming):
            v.err("A connection arrives at a reply that does not exist", node_id)
        for r in data.replies:
            name = r.label or r.id
            if not NODE_ID.match(r.id):
                v.err("Reply id may only contain letters, digits, '-' and '_'", node_id)
            if not r.text.strip():
                v.err(f"Reply '{name}' is empty", node_id)
            elif (msg := check_syntax(r.text)):
                v.err(f"Reply '{name}': {msg}", node_id)
            if r.id not in incoming:
                v.warn(f"Nothing leads to reply '{name}'", node_id)


def _reply(box_id: str, source: str):
    async def run(state: FlowState) -> dict[str, Any]:
        text = render(source, base_context(state.get("vars") or {})).strip()
        if not text:
            return {}
        events.emit("message", node=box_id, text=text)
        return {"messages": [AIMessage(content=text, name=box_id)], "vars": output(box_id, text)}

    return run


NODE = RepliesNode()
