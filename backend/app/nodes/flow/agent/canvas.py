"""An Agent box's own canvas → instruction-engine inputs, and its checks.

Boxes (app/nodes/canvas/<type>/): instruction, condition, tool.
Each box adds itself (CanvasBox.contribute); the connections are read here, their
meaning comes from the two box types:
  instruction — tool          the tool is offered while the instruction is in play
  condition  → instruction    required: the instruction applies only while the condition holds
                              edge.data.role "trigger": one of its triggers (any one opens it)
  condition  → condition      the lower condition is checked only while the upper holds
  instruction → instruction   edge.data.kind: triggers | requires | blocks | overrides
                              (default requires: the lower one applies only after the upper)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from instruction_engine import Instruction, Link, ToolGate

from ....schema import LINK_KINDS, Canvas, Node

RULE_TYPES = {"instruction", "condition"}


@dataclass
class AgentBehavior:
    instructions: list[Instruction] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    tools: list[BaseTool] = field(default_factory=list)
    tool_gates: list[ToolGate] = field(default_factory=list)  # tools not always offered
    # node id → what the engine calls it (instructions use the node id)
    node_of_tool: dict[str, str] = field(default_factory=dict)


@dataclass
class BehaviorBuilder:
    """What canvas boxes add to while the behavior is built."""

    out: AgentBehavior
    var_types: dict[str, str]
    project_id: str
    by_id: dict[str, Instruction] = field(default_factory=dict)  # instructions + conditions, by box id
    tools_by_node: dict[str, Any] = field(default_factory=dict)  # box id → resolved ToolData


def edge_meaning(a: str, b: str) -> str | None:
    if a in RULE_TYPES and b in RULE_TYPES:
        return "only_when" if "condition" in (a, b) and {a, b} != {"condition"} else "link"
    if (a in RULE_TYPES and b == "tool") or (b in RULE_TYPES and a == "tool"):
        return "uses"
    return None


def build_behavior(canvas: Canvas, var_types: dict[str, str], project_id: str = "") -> AgentBehavior:
    from ... import CANVAS_BOXES

    acc = BehaviorBuilder(AgentBehavior(), var_types, project_id)
    nodes = {n.id: n for n in canvas.nodes if n.type in CANVAS_BOXES}
    for n in nodes.values():
        CANVAS_BOXES[n.type].contribute(acc, n)
    by_id, tools_by_node, out = acc.by_id, acc.tools_by_node, acc.out

    for e in canvas.edges:
        a, b = nodes.get(e.source), nodes.get(e.target)
        if a is None or b is None:
            continue
        meaning = edge_meaning(a.type, b.type)
        if meaning == "uses":
            rule, tool = (a, b) if a.type in RULE_TYPES else (b, a)
            # Only a tool offered "in sections" follows its sections; with a check of its
            # own (variables, AI, similarity) its connections are ignored (validator warns).
            if rule.id in by_id and tool.id in tools_by_node and tools_by_node[tool.id].gate.mode in ("always", "section"):
                by_id[rule.id].tools.append(tools_by_node[tool.id].name)
        elif meaning == "only_when":
            cond, rule = (a, b) if a.type == "condition" else (b, a)
            if cond.id in by_id and rule.id in by_id:
                if (e.data or {}).get("role") == "trigger":
                    by_id[rule.id].any_of.append(cond.id)
                else:
                    out.links.append(Link("requires", source=rule.id, target=cond.id))
        elif meaning == "link" and e.source in by_id and e.target in by_id:
            if a.type == "condition" and b.type == "condition":
                out.links.append(Link("requires", source=e.target, target=e.source))
                continue
            kind = (e.data or {}).get("kind") or "requires"
            if kind not in LINK_KINDS:
                continue
            if kind == "requires":  # drawn upper → lower: the lower one requires the upper
                out.links.append(Link("requires", source=e.target, target=e.source))
            else:
                out.links.append(Link(kind, source=e.source, target=e.target))  # type: ignore[arg-type]

    # Expression conditions change when tools write variables: check them again then.
    writers = [d.name for d in tools_by_node.values() if d.set_state or any(c.set_state for c in d.cases)]
    for ins in by_id.values():
        if ins.predicate is not None:  # a mention check just gives the same answer
            ins.recheck_after_tools = list(writers)

    out.instructions = list(by_id.values())
    return out


class CanvasChecks:
    """Issue reporting for the boxes of one agent's canvas (issues belong to the agent box)."""

    def __init__(self, v: Any, agent_id: str, canvas: Canvas) -> None:
        self.v = v
        self.agent_id = agent_id
        self.canvas = canvas
        self.boxes: dict[str, Node] = {b.id: b for b in canvas.nodes}
        self.variables: set[str] = v.variables
        self.models = v.models
        self.project_id: str = v.project.id
        self.tool_names: dict[str, str] = {}  # tool name → box id, to catch duplicates

    def err(self, msg: str, sub: str | None = None) -> None:
        self.v.err(msg, self.agent_id, sub)

    def warn(self, msg: str, sub: str | None = None) -> None:
        self.v.warn(msg, self.agent_id, sub)


def check_canvas(v: Any, agent_id: str, canvas: Canvas) -> None:
    from ... import CANVAS_BOXES

    c = CanvasChecks(v, agent_id, canvas)
    for b in canvas.nodes:
        box = CANVAS_BOXES.get(b.type)
        if box is None:
            c.err(f"Unknown box type '{b.type}'", b.id)
            continue
        try:
            d = box.Data.model_validate(b.data)
        except ValidationError as exc:
            c.err(f"Invalid settings: {exc.errors()[0]['msg']}", b.id)
            continue
        box.validate(c, b, d)

    for e in canvas.edges:
        a, t = c.boxes.get(e.source), c.boxes.get(e.target)
        if a is None or t is None:
            c.err(f"Connection {e.id} points to a box that does not exist")
            continue
        if edge_meaning(a.type, t.type) is None:
            c.err(f"A {a.type} box can't be connected to a {t.type} box", e.source)
