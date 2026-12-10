"""Checks a project before it runs. Every issue names the box it belongs to, so the
studio can mark it on the canvas."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from ..runtime.models import CONVERSATION, ModelError, Models
from ..nodes import FLOW_NODES
from ..schema import Project

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NODE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class Issue(BaseModel):
    level: Literal["error", "warning"]
    message: str
    node: str | None = None  # flow node id
    agent_node: str | None = None  # box inside that agent's canvas


class Checks:
    """What box checks get (FlowNode.validate): the project, its connections, the declared
    variables, and err / warn / check_model to report issues."""

    def __init__(self, project: Project, models: Models) -> None:
        self.project = project
        self.models = models
        self.issues: list[Issue] = []
        self.nodes = {n.id: n for n in project.flow.nodes}
        self.out_edges: dict[str, list] = {}
        self.variables: set[str] = set()

    def err(self, msg: str, node: str | None = None, sub: str | None = None) -> None:
        self.issues.append(Issue(level="error", message=msg, node=node, agent_node=sub))

    def warn(self, msg: str, node: str | None = None, sub: str | None = None) -> None:
        self.issues.append(Issue(level="warning", message=msg, node=node, agent_node=sub))

    def check_model(self, pid: str | None, node: str, what: str = "Model", kinds: tuple[str, ...] = CONVERSATION,
                    required: bool = True, decisions_api: bool = False) -> None:
        known = self.models.profiles
        if not pid:
            if required:
                self.err(f"{what}: pick a model (⚙ Models holds the list)", node)
            return
        if pid not in known:
            self.err(f"{what}: the chosen model was removed, pick another (⚙ Models)", node)
        elif known[pid].kind not in kinds:
            self.err(f"{what}: '{known[pid].model}' is added as {known[pid].kind}, pick {'an LLM' if kinds[0] == 'chat' else f'a {kinds[0]} model'}", node)
        elif known[pid].decisions_api and not decisions_api:
            self.err(f"{what}: '{known[pid].model}' only answers yes/no decisions and can't be used here", node)


def validate(project: Project, models: Models | None = None) -> list[Issue]:
    v = Checks(project, models or Models())
    nodes = v.nodes

    typed: dict[str, Any] = {}
    for n in project.flow.nodes:
        if not NODE_ID.match(n.id):
            v.err("Box id may only contain letters, digits, '-' and '_'", n.id)
        box = FLOW_NODES.get(n.type)
        if box is None:
            v.err(f"Unknown box type '{n.type}'", n.id)
            continue
        try:
            typed[n.id] = box.Data.model_validate(n.data)
        except ValidationError as exc:
            v.err(f"Invalid settings: {exc.errors()[0]['msg']}", n.id)

    entries = [n for n in project.flow.nodes if n.type == "state"]
    if len(entries) != 1:
        v.err("The flow needs exactly one State box" if not entries else "The flow has more than one State box")

    out_edges = v.out_edges
    for e in project.flow.edges:
        if e.source not in nodes or e.target not in nodes:
            v.err(f"Connection {e.id} points to a box that does not exist")
            continue
        if nodes[e.target].type == "state":
            v.err("Nothing can connect into the State box", e.source)
        out_edges.setdefault(e.source, []).append(e)

    v.issues += _shape_issues(project, nodes, out_edges)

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
                v.warn("Not reachable from State: it never runs", n.id)

    state = FLOW_NODES.get("state")
    if entries and state is not None and isinstance(typed.get(entries[0].id), state.Data):
        v.variables = state.declare_variables(v, entries[0].id, typed[entries[0].id])

    for nid, data in typed.items():
        FLOW_NODES[nodes[nid].type].validate(v, nid, data)

    return v.issues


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

    def box(n) -> Any:
        return FLOW_NODES.get(n.type)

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
        speaks, what = getattr(box(node), "speaks", None), getattr(box(node), "ends_turn", None)
        if not project.interactive:
            if speaks:
                err(f"'{speaks}' talks to a user: this project is not interactive", node.id)
        elif what:
            exits = getattr(box(node), "exit_handles", ())
            said = [e for e in edges if e.sourceHandle not in exits]
            if any(kind(e.target) != "response" for e in said):
                err(f"Nothing can run after {what}: connect it only to the Response block", node.id)
            elif not any(kind(e.target) == "response" for e in said):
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


def has_errors(issues: list[Issue]) -> bool:
    return any(i.level == "error" for i in issues)


__all__ = ["Issue", "Checks", "validate", "has_errors", "ModelError", "IDENT", "NODE_ID"]
