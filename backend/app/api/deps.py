"""Helpers every router uses: the app-wide services and project lookup."""

from __future__ import annotations

from fastapi import HTTPException, Request

from .. import storage
from ..conversations import ConversationService
from ..runtime.runner import Runtime
from ..schema import Project
from ..testing import TestRunner


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def convs(request: Request) -> ConversationService:
    return request.app.state.convs


def test_runner(request: Request) -> TestRunner:
    return request.app.state.tests


def project_or_404(project_id: str) -> Project:
    """The saved project, or 404."""
    try:
        return storage.load_project(project_id)
    except storage.NotFound:
        raise HTTPException(404, f"Project '{project_id}' not found")
