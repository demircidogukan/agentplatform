from __future__ import annotations

from typing import Any

from instruction_engine import Similarity
from instruction_engine import ToolGate as EngineToolGate

from ....schema import Node
from ....templating import base_context, check_syntax, evaluate
from ...base import CanvasBox
from .data import ToolData
from .runtime import RESERVED_PARAMS, build_tool, resolve_tool


def tool_gate(d: ToolData) -> EngineToolGate | None:
    """The tool box's "Offered" setting → a ToolGate (None = always offered)."""
    g = d.gate
    if g.mode == "expression" and g.expression.strip():
        expression = g.expression

        def check(variables: dict[str, Any]) -> bool:
            return bool(evaluate(expression, base_context(variables)))

        return EngineToolGate(d.name, "predicate", predicate=check)
    if g.mode == "ai" and g.condition.strip():
        return EngineToolGate(d.name, "ai", condition=g.condition.strip())
    if g.mode == "similarity":
        examples = tuple(s.strip() for s in g.examples if s.strip())
        if examples:
            return EngineToolGate(d.name, "similarity", similar=Similarity(examples, g.threshold))
    return None


class ToolBox(CanvasBox):
    type = "tool"
    Data = ToolData

    def contribute(self, out, box: Node) -> None:
        try:
            d = resolve_tool(out.project_id, ToolData.model_validate(box.data))
        except KeyError:  # its knowledge base is gone: the validator reports it
            return
        out.tools_by_node[box.id] = d
        out.out.tools.append(build_tool(d, out.var_types, out.project_id))
        out.out.node_of_tool[d.name] = box.id
        if (gate := tool_gate(d)) is not None:
            out.out.tool_gates.append(gate)

    def validate(self, c, box: Node, d: ToolData) -> None:
        from ....compiler.validate import IDENT

        if d.kind == "knowledge":
            try:
                d = resolve_tool(c.project_id, d)
            except KeyError:
                c.err("The knowledge base of this tool no longer exists: remove the tool", box.id)
                return
        if not IDENT.match(d.name or ""):
            c.err("Tool name must be letters, digits and _", box.id)
        elif d.name in c.tool_names:
            c.err(f"Two tools are called '{d.name}'", box.id)
        c.tool_names[d.name] = box.id
        for p in d.parameters:
            if not IDENT.match(p.name or "") or p.name in RESERVED_PARAMS:
                c.err(f"Input name '{p.name}' is not allowed", box.id)
        if d.kind == "mock":
            if not d.cases:
                c.err("A mock tool needs at least one response", box.id)
            for case in d.cases:
                if (msg := check_syntax(case.when, expression=True)) or (msg := check_syntax(case.output)):
                    c.err(f"Response '{case.label}': {msg}", box.id)
        elif d.kind == "http":
            if not d.http.url.strip():
                c.err("The HTTP tool needs a URL", box.id)
            for label, text in [("URL", d.http.url), ("Body", d.http.body)] + [(h.name, h.value) for h in d.http.headers + d.http.query]:
                if (msg := check_syntax(text)):
                    c.err(f"{label}: {msg}", box.id)
        elif d.kind == "python":
            if "def run" not in d.code:
                c.err("The code must define run(args, state)", box.id)
            else:
                try:
                    compile(d.code, d.name, "exec")
                except SyntaxError as exc:
                    c.err(f"Python, line {exc.lineno}: {exc.msg}", box.id)
        elif d.kind == "mcp":
            if d.server.transport == "stdio" and not d.server.command.strip():
                c.err("The MCP server needs a command", box.id)
            if d.server.transport != "stdio" and not d.server.url.strip():
                c.err("The MCP server needs a URL", box.id)
            if not (d.mcp_tool or d.name):
                c.err("Pick the MCP tool to call", box.id)
        if d.kind != "mock" and (msg := check_syntax(d.output)):
            c.err(f"Output: {msg}", box.id)
        if d.gate.mode == "expression" and (msg := check_syntax(d.gate.expression, expression=True)):
            c.err(f"Offered when: {msg}", box.id)
        elif d.gate.mode == "ai" and not d.gate.condition.strip():
            c.err("Offered when: describe the situation the AI should look for", box.id)
        elif d.gate.mode == "ai" and (msg := check_syntax(d.gate.condition)):
            c.err(f"Offered when: {msg}", box.id)
        elif d.gate.mode == "similarity" and not any(s.strip() for s in d.gate.examples):
            c.err("Offered when: add at least one example message", box.id)
        sections = [e for e in c.canvas.edges if box.id in (e.source, e.target)
                    and (c.boxes.get(e.target if e.source == box.id else e.source) or box).type in ("instruction", "condition")]
        if d.gate.mode == "section" and not sections:
            c.err("Offered in sections: pick at least one section", box.id)
        elif d.gate.mode in ("expression", "ai", "similarity") and sections:
            c.warn("Offered by its own check: its connections to sections are ignored", box.id)
        for u in d.set_state + [u for case in d.cases for u in case.set_state]:
            if u.variable and u.variable not in c.variables:
                c.warn(f"Updates '{u.variable}', which is not declared on State", box.id)


NODE = ToolBox()
