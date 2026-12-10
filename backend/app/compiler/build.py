"""Project → compiled LangGraph.

Every flow box becomes graph nodes (app/nodes/flow/<type>/node.py says which).
A Router decides where to go next with `Command(goto=...)`; every other box follows its
drawn connections (several connections = parallel branches); a box with none ends the turn.
A box that runs saves what it produced in vars["nodes"][<box id>] and writes no variable
(only Set variables, tools and State do).
Each user message runs the flow once from the State box (as does opening a
conversation without a message), except when an "Ask the user" box is
waiting: then the message is its answer and the flow continues from there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from ..nodes import FLOW_NODES, ROW, WAIT
from ..nodes.flow.state.node import StateData
from ..runtime.models import Models
from ..schema import Project
from .state import FlowState
from .validate import has_errors, validate

__all__ = ["CompileError", "FlowBuilder", "compile_project", "ROW", "WAIT"]


class CompileError(ValueError):
    def __init__(self, issues: list) -> None:
        super().__init__("; ".join(i.message for i in issues if i.level == "error"))
        self.issues = issues


class FlowBuilder:
    """What box compilers get: the project, models, connections and the State box's variables."""

    def __init__(self, project: Project, models: Models, runtime_dir: Path) -> None:
        self.project = project
        self.models = models
        self.runtime_dir = runtime_dir
        self.nodes = {n.id: n for n in project.flow.nodes}
        self.targets: dict[str, list[tuple[str | None, str]]] = {}
        for e in project.flow.edges:
            if e.source in self.nodes and e.target in self.nodes:
                self.targets.setdefault(e.source, []).append((e.sourceHandle, self.landing(e)))
        entry = next(n for n in project.flow.nodes if n.type == "state")
        self.entry = entry
        self.state_data = StateData.model_validate(entry.data)
        self.var_types = {v.name: v.type for v in self.state_data.variables}

    def landing(self, e: Any) -> str:
        """The graph node a connection lands on (a Replies row, an Ask box's wait…)."""
        box = FLOW_NODES.get(self.nodes[e.target].type)
        return box.target(e.target, e.targetHandle) if box else e.target

    def next_of(self, node_id: str, handle: str | None = None) -> list[str]:
        return [t for h, t in self.targets.get(node_id, []) if handle is None or h == handle]

    def build(self) -> StateGraph:
        graph = StateGraph(FlowState)
        parts = [FLOW_NODES[node.type].compile(self, node) for node in self.project.flow.nodes]
        for part in parts:
            for name, fn, destinations in part.nodes:
                if destinations is None:
                    graph.add_node(name, fn)
                else:
                    graph.add_node(name, fn, destinations=destinations)
        graph.add_edge(START, self.entry.id)
        for part in parts:
            for source in part.exits:
                for target in dict.fromkeys(part.successors):
                    graph.add_edge(source, target)
                if not part.successors:
                    graph.add_edge(source, END)
        return graph


def compile_project(project: Project, models: Models, runtime_dir: Path, checkpointer: Any = None):
    issues = validate(project, models)
    if has_errors(issues):
        raise CompileError(issues)
    graph = FlowBuilder(project, models, runtime_dir).build()
    return graph.compile(checkpointer=checkpointer, name=project.id)
