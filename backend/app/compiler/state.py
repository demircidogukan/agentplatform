"""The flow's graph state and the state-update rows boxes use."""

from __future__ import annotations

from typing import Annotated, Any, Sequence

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from instruction_engine.middleware import merge_dicts

from ..schema import StateUpdate
from ..templating import base_context, coerce, evaluate


class FlowState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    # Conversation variables declared on the State box (and any a box writes).
    vars: Annotated[dict[str, Any], merge_dicts]
    # Instruction-engine memory per agent box: {node_id: session}.
    sessions: Annotated[dict[str, dict[str, Any]], merge_dicts]


def apply_updates(
    updates: Sequence[StateUpdate],
    current: dict[str, Any],
    var_types: dict[str, str],
    args: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Run state-update rows in order; each row sees the previous rows' results.
    `extra` (e.g. result=…) is available to formulas."""
    values = dict(current)
    changed: dict[str, Any] = {}
    for u in updates:
        if not u.variable:
            continue
        kind = var_types.get(u.variable, "string")
        ctx = base_context(values, args=args or {}, **extra)
        if u.action == "set":
            value = coerce(u.input, kind)
        elif u.action == "add":
            value = coerce(coerce(values.get(u.variable), "number") + coerce(u.input, "number"), kind if kind in ("number", "integer") else "number")
        elif u.action == "copy":
            source = str(u.input or "")
            if source == "result" or source.startswith("result."):
                found: Any = extra.get("result")
                for part in source.split(".")[1:]:
                    found = found.get(part) if isinstance(found, dict) else None
                value = coerce(found, kind)
            else:
                value = coerce((args or {}).get(source), kind)
        else:  # formula
            value = coerce(evaluate(u.value or str(u.input or ""), ctx), kind)
        values[u.variable] = value
        changed[u.variable] = value
    return changed
