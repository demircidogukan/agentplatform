"""The Agent box's "User prompt": what the model reads instead of this turn's user message.

Only the model call is changed. The conversation keeps what the user really wrote, and the
instruction engine picks instructions and tools from that.
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.config import get_config
from typing_extensions import NotRequired

from instruction_engine import events


class _PromptState(AgentState):
    user_prompt: NotRequired[dict[str, str] | None]  # {"id": the message it replaces, "text": ...}


class UserPromptMiddleware(AgentMiddleware):
    state_schema = _PromptState

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        wanted = request.state.get("user_prompt")
        if wanted:
            request = request.override(messages=[
                m.model_copy(update={"content": wanted["text"]}) if m.id == wanted["id"] else m
                for m in request.messages
            ])
        return await handler(request)


class SentRecorderMiddleware(AgentMiddleware):
    """Reports each reply request as it goes to the model (the "sent" event), when the run asks
    for it (configurable "record_sent": the studio's test chat). Keep it innermost."""

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if (get_config().get("configurable") or {}).get("record_sent"):
            try:
                events.emit("sent", **_sent(request))
            except Exception as exc:  # showing the prompt must never break the turn
                events.emit("warning", where="sent", error=repr(exc))
        return await handler(request)


def _sent(request: Any) -> dict[str, Any]:
    system = request.system_message.content if request.system_message is not None else []
    if isinstance(system, str):
        system = [system]
    messages = []
    for m in request.messages:
        out: dict[str, Any] = {"role": m.type, "content": m.content}
        if getattr(m, "tool_calls", None):
            out["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
        if m.type == "tool":
            out["name"] = m.name
        messages.append(out)
    return {"system": [p.get("text", "") if isinstance(p, dict) else str(p) for p in system], "messages": messages,
            "tools": [t if isinstance(t, dict) else convert_to_openai_tool(t) for t in request.tools]}
