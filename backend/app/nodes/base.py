"""What every box type provides. One folder per type (flow/<type>/node.py,
canvas/<type>/node.py) defines a subclass and exports it as NODE; app/nodes/__init__.py
collects them, so adding or removing a folder adds or removes the box type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, ClassVar

from ..schema import Loose, Node

if TYPE_CHECKING:
    from ..compiler.build import FlowBuilder
    from ..compiler.validate import Checks
    from .flow.agent.canvas import BehaviorBuilder, CanvasChecks

WAIT = "__wait"  # suffix of the graph node where an "Ask the user" box waits
ROW = "__row__"  # <replies box id>__row__<row id>: the graph node of one reply


def output(node_id: str, value: Any) -> dict[str, Any]:
    """The `vars` update that records a box's output; merge_vars keeps the other boxes'."""
    from ..schema import OUTPUTS

    return {OUTPUTS: {node_id: value}}


@dataclass
class GraphPart:
    """What one flow box adds to the LangGraph graph.

    nodes:      (graph node name, function, destinations); destinations is set only for
                nodes that return Command(goto=...), None otherwise.
    exits:      graph nodes that continue along the box's drawn connections.
    successors: where those exits lead; empty = the turn ends there.
    """

    nodes: list[tuple[str, Callable[..., Any], tuple[str, ...] | None]]
    exits: list[str] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)


class FlowNode:
    """A box on the project's flow canvas."""

    type: ClassVar[str]
    Data: ClassVar[type[Loose]]
    # Flow rules (compiler/validate.py and the studio's flowEdgeAllowed read these, never type names):
    # speaks:    talks to a user, so it can't be in a non-interactive project; the name issues use.
    # ends_turn: in an interactive project only the Response block may follow it; the name issues use.
    speaks: ClassVar[str | None] = None
    ends_turn: ClassVar[str | None] = None
    # exit_handles: connection dots that leave before the box said anything, so ends_turn
    # does not apply to them (the Agent's Select slice).
    exit_handles: ClassVar[tuple[str, ...]] = ()

    def target(self, node_id: str, handle: str | None) -> str:
        """The graph node a connection arriving at this box (on `handle`) lands on."""
        return node_id

    def compile(self, b: "FlowBuilder", node: Node) -> GraphPart:
        raise NotImplementedError

    def validate(self, v: "Checks", node_id: str, data: Any) -> None:
        """Report issues with v.err / v.warn. `data` is already a valid self.Data."""


class CanvasBox:
    """A box inside an Agent box's own canvas."""

    type: ClassVar[str]
    Data: ClassVar[type[Loose]]

    def contribute(self, out: "BehaviorBuilder", box: Node) -> None:
        """Add what this box means for the agent (instructions, tools...)."""

    def validate(self, c: "CanvasChecks", box: Node, data: Any) -> None:
        """Report issues with c.err / c.warn. `data` is already a valid self.Data."""


# Notes sent to a model when the conversation gives it no user message to answer.
CONTINUE_NOTE = ("(No new user message. Continue the conversation from your last message above: "
                 "follow your instructions for this point of the conversation.)")
OPENING_NOTE = ("(No user message yet: the conversation was just opened. "
                "Speak first, following your instructions.)")
TASK_NOTE = "(There is no input message. Do your task following your instructions.)"


def model_name(model: Any) -> str:
    return getattr(model, "model_name", None) or getattr(model, "model", None) or ""
