"""Projects: CRUD, validation and the prompt preview."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .. import conversations, knowledge, storage, testing
from ..compiler.validate import validate
from ..preview import PreviewRequest, preview_prompt
from ..schema import Project
from .deps import project_or_404, runtime

log = logging.getLogger("agent_studio")

router = APIRouter()


class NewProject(BaseModel):
    name: str
    interactive: bool = True


@router.get("/api/projects")
def list_projects() -> list[dict]:
    return storage.list_projects()


@router.post("/api/projects")
def create_project(body: NewProject) -> dict:
    return storage.new_project(body.name.strip() or "Untitled", body.interactive).model_dump(mode="json")


@router.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    return project_or_404(project_id).model_dump(mode="json")


@router.put("/api/projects/{project_id}")
def save_project(project_id: str, body: Project, request: Request) -> dict:
    if body.id != project_id:
        raise HTTPException(400, "Project id does not match the URL")
    project_or_404(project_id)
    saved = storage.save_project(body)
    runtime(request).forget(project_id)
    return {"project": saved.model_dump(mode="json"), "issues": [i.model_dump() for i in validate(saved)]}


@router.delete("/api/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict:
    project_or_404(project_id)
    storage.delete_project(project_id)
    # The rest is best effort: the project is gone either way.
    try:
        await runtime(request).delete_project(project_id)
    except Exception:
        log.exception("Could not delete the conversations of project %s", project_id)
    for cleanup in (knowledge.delete_project_kbs, testing.delete_project, conversations.delete_project_log):
        try:
            cleanup(project_id)
        except Exception:
            log.exception("Cleanup %s failed for project %s", cleanup.__name__, project_id)
    return {"ok": True}


@router.post("/api/projects/{project_id}/validate")
def validate_project(project_id: str, body: Project | None = None) -> dict:
    project = body or project_or_404(project_id)
    return {"issues": [i.model_dump() for i in validate(project)]}


@router.post("/api/projects/{project_id}/agents/{agent_id}/preview")
async def preview(project_id: str, agent_id: str, body: PreviewRequest) -> dict:
    """The prompt an Agent box would send for a message and variables; see app/preview.py."""
    project = body.project or project_or_404(project_id)
    if project.id != project_id:
        raise HTTPException(400, "Project id does not match the URL")
    try:
        return await preview_prompt(project, agent_id, body)
    except Exception as exc:  # no model picked, bad box settings, a broken template...
        raise HTTPException(422, str(exc)[:600])
