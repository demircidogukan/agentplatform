from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from instruction_engine import events

from ....compiler.state import FlowState
from ....schema import USER_MESSAGE, Loose, Node
from ....templating import base_context, check_syntax, render
from ...base import WAIT, FlowNode, GraphPart, output


class HumanInputData(Loose):
    title: str = "Ask the user"
    prompt: str = ""  # Jinja; sent before waiting (optional)


class HumanInputNode(FlowNode):
    """Two graph nodes: <id> sends the question, <id>__wait pauses until the next message."""

    type = "human_input"
    speaks = "Ask the user"
    Data = HumanInputData

    def compile(self, b, node: Node) -> GraphPart:
        data = HumanInputData.model_validate(node.data)
        successors = b.next_of(node.id)

        async def ask(state: FlowState) -> Command:
            text = render(data.prompt, base_context(state.get("vars") or {})).strip()
            update: dict[str, Any] = {}
            if text:
                events.emit("message", node=node.id, text=text)
                update["messages"] = [AIMessage(content=text, name=node.id)]
            return Command(update=update, goto=node.id + WAIT)

        async def wait(state: FlowState) -> dict[str, Any]:
            answer = interrupt({"node": node.id, "prompt": data.prompt})
            text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
            return {"messages": [HumanMessage(content=text)], "vars": {USER_MESSAGE: text, **output(node.id, text)}}

        return GraphPart(
            [(node.id, ask, (node.id + WAIT, *dict.fromkeys(successors or [END]))), (node.id + WAIT, wait, None)],
            [node.id + WAIT], successors)

    def validate(self, v, node_id: str, data: HumanInputData) -> None:
        if (msg := check_syntax(data.prompt)):
            v.err(f"Question: {msg}", node_id)


NODE = HumanInputNode()
