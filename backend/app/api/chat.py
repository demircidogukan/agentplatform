"""The public chat API: one turn (JSON or SSE stream) and conversation history."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..compiler.build import CompileError
from ..runtime.models import ModelError
from .deps import convs, project_or_404, runtime

router = APIRouter()


class Interrupted(BaseModel):
    """The user spoke over the last reply (voice barge-in): what they heard of it, and the box that said it."""
    heard: str = ""
    node: str | None = None


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str | None = None
    state: dict[str, Any] | None = None  # variable overrides for a new conversation
    trace_id: str | None = None
    stream: bool = False
    interrupted: Interrupted | None = None  # cut the last reply to what was heard before this message


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@router.post("/api/v1/agents/{project_id}/chat")
async def chat(project_id: str, body: ChatRequest, request: Request,
               x_trace_id: str | None = Header(default=None), x_source: str | None = Header(default=None)):
    project = project_or_404(project_id)
    source = "chat" if x_source == "studio" else "api"
    events = convs(request).turn(project, conversation_id=body.conversation_id, message=body.message,
                                 state=body.state, trace_id=body.trace_id or x_trace_id, source=source,
                                 label="test chat" if source == "chat" else "",
                                 interrupted=body.interrupted.model_dump() if body.interrupted else None)
    if body.stream:
        async def gen():
            async for event in events:
                yield _sse(event)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async for event in events:
        if event["type"] == "done":
            out = {k: v for k, v in event.items() if k != "type"}
            out["reply"] = "\n\n".join(m["text"] for m in event["messages"] if m["role"] == "assistant" and m.get("kind") != "progress")
            return out
        if event["type"] == "error":
            status = 422 if event.get("issues") else 400
            return JSONResponse({"detail": event["message"], "issues": event.get("issues")}, status_code=status)
    raise HTTPException(500, "The turn ended without a result")


@router.get("/api/v1/agents/{project_id}/conversations/{conversation_id}")
async def conversation(project_id: str, conversation_id: str, request: Request) -> dict:
    try:
        found = await runtime(request).history(project_or_404(project_id), conversation_id)
    except CompileError as exc:
        raise HTTPException(422, f"The flow has errors: {exc}"[:600])
    except ModelError as exc:
        raise HTTPException(422, str(exc)[:600])
    if found is None:
        raise HTTPException(404, "Conversation not found")
    return found
