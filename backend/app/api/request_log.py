"""The request log: every turn, searchable, and one conversation's requests."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .. import conversations
from .deps import project_or_404

router = APIRouter()


@router.get("/api/projects/{project_id}/requests")
def list_requests(project_id: str, trace_id: str = "", conversation_id: str = "", q: str = "", source: str = "",
                  status: str = "", date_from: str = "", date_to: str = "", limit: int = 100, offset: int = 0) -> dict:
    project_or_404(project_id)
    return conversations.list_requests(project_id, trace_id=trace_id, conversation_id=conversation_id, q=q,
                                       source=source, status=status, date_from=date_from, date_to=date_to,
                                       limit=min(limit, 500), offset=offset)


@router.get("/api/projects/{project_id}/conversations/{conversation_id}")
def conversation_log(project_id: str, conversation_id: str) -> dict:
    found = conversations.conversation_log(project_id, conversation_id)
    if found is None:
        raise HTTPException(404, "No requests for this conversation")
    return found
