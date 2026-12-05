from __future__ import annotations

from typing import Any

from ....compiler.state import FlowState
from ....schema import Loose, Node
from ...base import FlowNode, GraphPart


class ResponseData(Loose):
    title: str = "Response"


class ResponseNode(FlowNode):
    type = "response"
    Data = ResponseData

    def compile(self, b, node: Node) -> GraphPart:
        ResponseData.model_validate(node.data)

        async def run(state: FlowState) -> dict[str, Any]:
            return {}

        return GraphPart([(node.id, run, None)], [node.id], [])


NODE = ResponseNode()
