"""Box types, one folder each. Adding a folder with a node.py that exports NODE adds a
box type; deleting the folder removes it.

    flow/<type>/node.py     FlowNode: data model, graph compile, validation
    canvas/<type>/node.py   CanvasBox: data model, what it adds to the agent, validation

The frontend mirrors this in frontend/src/nodes/<flow|canvas>/<type>/.
"""

from __future__ import annotations

import importlib
import pkgutil

from .base import ROW, WAIT, CanvasBox, FlowNode, GraphPart


def _load(package: str) -> dict:
    pkg = importlib.import_module(f"{__name__}.{package}")
    found = {}
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
        if info.ispkg:
            node = importlib.import_module(f"{pkg.__name__}.{info.name}.node").NODE
            found[node.type] = node
    return found


CANVAS_BOXES: dict[str, CanvasBox] = _load("canvas")
FLOW_NODES: dict[str, FlowNode] = _load("flow")
FLOW_NODE_TYPES = {t: n.Data for t, n in FLOW_NODES.items()}
AGENT_NODE_TYPES = {t: n.Data for t, n in CANVAS_BOXES.items()}

__all__ = ["FLOW_NODES", "CANVAS_BOXES", "FLOW_NODE_TYPES", "AGENT_NODE_TYPES", "FlowNode", "CanvasBox",
           "GraphPart", "WAIT", "ROW"]
