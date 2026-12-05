"""Checks a project before it runs. Every issue names the box it belongs to, so the
studio can mark it on the canvas."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from ..runtime.models import (CONVERSATION, EMBEDDING, ENGINE_ROLES, ROLE_KINDS, ModelError,
                              Models)
from ..schema import (
    AGENT_NODE_TYPES,
    FLOW_NODE_TYPES,
    OUTPUTS,
    AgentData,
    HumanInputData,
    LLMData,
    Project,
    RepliesData,
    RouterData,
    SetStateData,
    StateData,
    ToolData,
)
from ..templating import check_syntax
from .agent_canvas import edge_meaning
from .tools import RESERVED_PARAMS, resolve_tool

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NODE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class Issue(BaseModel):
    level: Literal["error", "warning"]
    message: str
    node: str | None = None  # flow node id
    agent_node: str | None = None  # box inside that agent's canvas


def validate(project: Project, models: Models | None = None) -> list[Issue]:
    issues: list[Issue] = []
    models = models or Models()

    def err(msg: str, node: str | None = None, sub: str | None = None) -> None:
        issues.append(Issue(level="error", message=msg, node=node, agent_node=sub))

    def warn(msg: str, node: str | None = None, sub: str | None = None) -> None:
        issues.append(Issue(level="warning", message=msg, node=node, agent_node=sub))

    nodes = {n.id: n for n in project.flow.nodes}
    known = models.profiles

    def check_model(pid: str | None, node: str, what: str = "Model", kinds: tuple[str, ...] = CONVERSATION,
                    required: bool = True, decisions_api: bool = False) -> None:
        if not pid:
            if required:
                err(f"{what}: pick a model (⚙ Models holds the list)", node)
            return
        if pid not in known:
            err(f"{what}: the chosen model was removed, pick another (⚙ Models)", node)
        elif known[pid].kind not in kinds:
            err(f"{what}: '{known[pid].model}' is added as {known[pid].kind}, pick {'an LLM' if kinds[0] == 'chat' else f'a {kinds[0]} model'}", node)
        elif known[pid].decisions_api and not decisions_api:
            err(f"{what}: '{known[pid].model}' only answers yes/no decisions and can't be used here", node)

    typed: dict[str, Any] = {}
    for n in project.flow.nodes:
        if not NODE_ID.match(n.id):
            err("Box id may only contain letters, digits, '-' and '_'", n.id)
        model = FLOW_NODE_TYPES.get(n.type)
        if model is None:
            err(f"Unknown box type '{n.type}'", n.id)
            continue
        try:
            typed[n.id] = model.model_validate(n.data)
        except ValidationError as exc:
            err(f"Invalid settings: {exc.errors()[0]['msg']}", n.id)

    entries = [n for n in project.flow.nodes if n.type == "state"]
    if len(entries) != 1:
        err("The flow needs exactly one State box" if not entries else "The flow has more than one State box")

    out_edges: dict[str, list] = {}
    for e in project.flow.edges:
        if e.source not in nodes or e.target not in nodes:
            err(f"Connection {e.id} points to a box that does not exist")
            continue
        if nodes[e.target].type == "state":
            err("Nothing can connect into the State box", e.source)
        out_edges.setdefault(e.source, []).append(e)

    issues += _shape_issues(project, nodes, out_edges)

    # reachability from State
    if len(entries) == 1:
        seen, todo = set(), [entries[0].id]
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            todo += [e.target for e in out_edges.get(cur, [])]
        for n in project.flow.nodes:
            if n.id not in seen:
                warn("Not reachable from State: it never runs", n.id)

    variables: set[str] = set()
    if entries and isinstance(typed.get(entries[0].id), StateData):
        for v in typed[entries[0].id].variables:
            if not IDENT.match(v.name or ""):
                err(f"Variable name '{v.name}' must be letters, digits and _", entries[0].id)
            if v.name == OUTPUTS:
                err(f"'{OUTPUTS}' is taken: box outputs are saved there", entries[0].id)
            if v.name in variables:
                err(f"Variable '{v.name}' is declared twice", entries[0].id)
            variables.add(v.name)

    for nid, data in typed.items():
        if isinstance(data, AgentData):
            check_model(data.model, nid, "Conversation model")
            for role in ENGINE_ROLES:
                check_model(getattr(data.engine_models, role), nid, f"{role.title()} model",
                            kinds=ROLE_KINDS[role], required=False, decisions_api=role == "relevance")
            if (msg := check_syntax(data.description)):
                err(f"Description: {msg}", nid)
            issues += _agent_issues(nid, data, variables, models, project.id)
        elif isinstance(data, LLMData):
            check_model(data.model, nid)
            for label, text in (("System", data.system), ("Prompt", data.prompt)):
                if (msg := check_syntax(text)):
                    err(f"{label}: {msg}", nid)
            if data.output == "json":
                if not data.fields:
                    err("JSON output needs at least one field", nid)
                for f in data.fields:
                    if not IDENT.match(f.name or ""):
                        err(f"Field name '{f.name}' must be letters, digits and _", nid)
            if nodes[nid].data.get("send_to_chat") and data.output == "text":
                err("An LLM call can no longer answer the user: use an Agent or a fixed reply", nid)
        elif isinstance(data, SetStateData):
            if not data.updates:
                warn("Nothing to set", nid)
            for u in data.updates:
                if u.variable and u.variable not in variables:
                    warn(f"Sets '{u.variable}', which is not declared on State", nid)
                if u.action == "formula" and (msg := check_syntax(u.value or str(u.input or ""), expression=True)):
                    err(f"'{u.variable}': {msg}", nid)
        elif isinstance(data, RepliesData):
            rows = [r.id for r in data.replies]
            if not rows:
                err("Add at least one reply", nid)
            if len(set(rows)) != len(rows):
                err("Two replies share an id", nid)
            incoming = [e.targetHandle for e in project.flow.edges if e.target == nid]
            if any(h not in rows for h in incoming):
                err("A connection arrives at a reply that does not exist", nid)
            for r in data.replies:
                name = r.label or r.id
                if not NODE_ID.match(r.id):
                    err("Reply id may only contain letters, digits, '-' and '_'", nid)
                if not r.text.strip():
                    err(f"Reply '{name}' is empty", nid)
                elif (msg := check_syntax(r.text)):
                    err(f"Reply '{name}': {msg}", nid)
                if r.id not in incoming:
                    warn(f"Nothing leads to reply '{name}'", nid)
        elif isinstance(data, HumanInputData):
            if (msg := check_syntax(data.prompt)):
                err(f"Question: {msg}", nid)
        elif isinstance(data, RouterData):
            if data.mode == "llm":
                check_model(data.model, nid, kinds=("decision",), decisions_api=True)
            if data.mode == "similarity":
                check_model(data.embedding_model, nid, "Embedding model", kinds=EMBEDDING)
            ids = [r.id for r in data.routes]
            if len(set(ids)) != len(ids):
                err("Two routes share an id", nid)
            if not data.routes:
                warn("No routes: everything goes to 'else'", nid)
            for r in data.routes:
                if data.mode == "rules" and (msg := check_syntax(r.expression, expression=True)):
                    err(f"Route '{r.label or r.id}': {msg}", nid)
                if data.mode == "llm" and not (r.description or r.label):
                    warn(f"Route '{r.id}' needs a description for the AI to choose it", nid)
                if data.mode == "similarity" and not any(s.strip() for s in r.examples):
                    warn(f"Route '{r.label or r.id}' has no example messages, so it is never chosen", nid)
            handles = set(ids) | {"else"}
            for e in out_edges.get(nid, []):
                if e.sourceHandle not in handles:
                    err(f"A connection leaves from an unknown route '{e.sourceHandle}'", nid)

    return issues


SPEAKING = {"replies": "Replies", "human_input": "Ask the user"}


def _shape_issues(project: Project, nodes: dict, out_edges: dict[str, list]) -> list[Issue]:
    """Who may answer the user, and what may come after it.

    Interactive: only agents and fixed replies talk to the user; an agent (or Replies box)
    ends the turn; nothing runs in parallel with the way to an agent, so exactly one
    agent can be streaming. Both kinds: at most one agent on any path."""
    issues: list[Issue] = []

    def err(msg: str, node: str | None = None) -> None:
        issues.append(Issue(level="error", message=msg, node=node))

    def kind(nid: str) -> str:
        return nodes[nid].type

    def reaches_agent(start: list[str]) -> bool:
        seen, todo = set(), list(start)
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if kind(cur) == "agent":
                return True
            todo += [e.target for e in out_edges.get(cur, [])]
        return False

    responses = [n for n in project.flow.nodes if n.type == "response"]
    if not responses:
        err("The flow needs a Response block")
    for extra in responses[1:]:
        err("The flow has more than one Response block", extra.id)
    for node in project.flow.nodes:
        edges = out_edges.get(node.id, [])
        if node.type == "response" and edges:
            err("Nothing can follow the Response block", node.id)
        if not project.interactive:
            if node.type in SPEAKING:
                err(f"'{SPEAKING[node.type]}' talks to a user: this project is not interactive", node.id)
        elif node.type in ("agent", "replies"):
            what = "an Agent" if node.type == "agent" else "Replies"
            if any(kind(e.target) != "response" for e in edges):
                err(f"Nothing can run after {what}: connect it only to the Response block", node.id)
            elif not any(kind(e.target) == "response" for e in edges):
                err(f"{what} must be connected to the Response block", node.id)
        if node.type == "agent" and reaches_agent([e.target for e in edges]):
            err("Another agent follows this one: a path can have only one agent", node.id)
        if project.interactive and node.type != "agent":
            branches: dict[str | None, set[str]] = {}
            for e in edges:
                if kind(e.target) != "response":
                    handle = e.sourceHandle if node.type == "router" else None
                    branches.setdefault(handle, set()).add(e.target)
            if any(len(t) > 1 and reaches_agent(list(t)) for t in branches.values()):
                err("These branches run in parallel and one leads to an agent: "
                    "nothing may run alongside the way to an agent", node.id)
    return issues


def _agent_issues(nid: str, data: AgentData, variables: set[str], models: Models,
                  project_id: str) -> list[Issue]:
    issues: list[Issue] = []

    def err(msg: str, sub: str | None = None) -> None:
        issues.append(Issue(level="error", message=msg, node=nid, agent_node=sub))

    def warn(msg: str, sub: str | None = None) -> None:
        issues.append(Issue(level="warning", message=msg, node=nid, agent_node=sub))

    boxes = {b.id: b for b in data.canvas.nodes}
    tool_names: dict[str, str] = {}
    for b in data.canvas.nodes:
        model = AGENT_NODE_TYPES.get(b.type)
        if model is None:
            err(f"Unknown box type '{b.type}'", b.id)
            continue
        try:
            d = model.model_validate(b.data)
        except ValidationError as exc:
            err(f"Invalid settings: {exc.errors()[0]['msg']}", b.id)
            continue
        if isinstance(d, ToolData):
            if d.kind == "knowledge":
                try:
                    d = resolve_tool(project_id, d)
                except KeyError:
                    err("The knowledge base of this tool no longer exists: remove the tool", b.id)
                    continue
            if not IDENT.match(d.name or ""):
                err("Tool name must be letters, digits and _", b.id)
            elif d.name in tool_names:
                err(f"Two tools are called '{d.name}'", b.id)
            tool_names[d.name] = b.id
            for p in d.parameters:
                if not IDENT.match(p.name or "") or p.name in RESERVED_PARAMS:
                    err(f"Input name '{p.name}' is not allowed", b.id)
            if d.kind == "mock":
                if not d.cases:
                    err("A mock tool needs at least one response", b.id)
                for c in d.cases:
                    if (msg := check_syntax(c.when, expression=True)) or (msg := check_syntax(c.output)):
                        err(f"Response '{c.label}': {msg}", b.id)
            elif d.kind == "http":
                if not d.http.url.strip():
                    err("The HTTP tool needs a URL", b.id)
                for label, text in [("URL", d.http.url), ("Body", d.http.body)] + [(h.name, h.value) for h in d.http.headers + d.http.query]:
                    if (msg := check_syntax(text)):
                        err(f"{label}: {msg}", b.id)
            elif d.kind == "python":
                if "def run" not in d.code:
                    err("The code must define run(args, state)", b.id)
                else:
                    try:
                        compile(d.code, d.name, "exec")
                    except SyntaxError as exc:
                        err(f"Python, line {exc.lineno}: {exc.msg}", b.id)
            elif d.kind == "mcp":
                if d.server.transport == "stdio" and not d.server.command.strip():
                    err("The MCP server needs a command", b.id)
                if d.server.transport != "stdio" and not d.server.url.strip():
                    err("The MCP server needs a URL", b.id)
                if not (d.mcp_tool or d.name):
                    err("Pick the MCP tool to call", b.id)
            if d.kind != "mock" and (msg := check_syntax(d.output)):
                err(f"Output: {msg}", b.id)
            if d.gate.mode == "expression" and (msg := check_syntax(d.gate.expression, expression=True)):
                err(f"Offered when: {msg}", b.id)
            elif d.gate.mode == "ai" and not d.gate.condition.strip():
                err("Offered when: describe the situation the AI should look for", b.id)
            elif d.gate.mode == "similarity" and not any(s.strip() for s in d.gate.examples):
                err("Offered when: add at least one example message", b.id)
            sections = [e for e in data.canvas.edges if b.id in (e.source, e.target)
                        and (boxes.get(e.target if e.source == b.id else e.source) or b).type in ("instruction", "condition")]
            if d.gate.mode == "section" and not sections:
                err("Offered in sections: pick at least one section", b.id)
            elif d.gate.mode in ("expression", "ai", "similarity") and sections:
                warn("Offered by its own check: its connections to sections are ignored", b.id)
            for u in d.set_state + [u for c in d.cases for u in c.set_state]:
                if u.variable and u.variable not in variables:
                    warn(f"Updates '{u.variable}', which is not declared on State", b.id)
        elif b.type == "instruction" and not (b.data.get("when") or b.data.get("then")):
            warn("Empty instruction: it is ignored", b.id)
        elif b.type == "condition":
            if b.data.get("mode", "expression") == "expression":
                if (msg := check_syntax(b.data.get("expression", ""), expression=True)):
                    err(msg, b.id)
            elif b.data.get("mode") == "similarity":
                if not any(str(s).strip() for s in b.data.get("examples") or []):
                    err("Add at least one example message", b.id)
            elif not (b.data.get("condition") or "").strip():
                err("Describe the situation the AI should look for", b.id)
            if not any(e.source == b.id or e.target == b.id for e in data.canvas.edges):
                warn("Condition is not connected to anything", b.id)

    for e in data.canvas.edges:
        a, c = boxes.get(e.source), boxes.get(e.target)
        if a is None or c is None:
            err(f"Connection {e.id} points to a box that does not exist")
            continue
        if edge_meaning(a.type, c.type) is None:
            err(f"A {a.type} box can't be connected to a {c.type} box", e.source)
    return issues


def has_errors(issues: list[Issue]) -> bool:
    return any(i.level == "error" for i in issues)


__all__ = ["Issue", "validate", "has_errors", "ModelError"]
