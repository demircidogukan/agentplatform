"""The Agent box's "User prompt": what the model reads instead of this turn's user message.

Only the model call is changed. The conversation keeps what the user really wrote, and the
instruction engine picks instructions and tools from that.
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from typing_extensions import NotRequired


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
