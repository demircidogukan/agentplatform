"""The shared model list and its API keys (keys never leave the server)."""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .. import storage
from ..runtime.models import DECISIONS_API_ROLES, ENGINE_ROLES, ROLE_KINDS, builtin_defaults
from ..schema import ModelProfile
from .deps import runtime

router = APIRouter()


def _models_view() -> dict:
    keys = storage.load_model_secrets()
    return {"models": [m.model_dump(mode="json") for m in storage.load_models()],
            "keys": {k: True for k in keys},  # which models have a key; keys never leave the server
            "server_key": bool(os.environ.get("OPENROUTER_API_KEY")),
            "roles": list(ENGINE_ROLES), "builtin": builtin_defaults(),
            # what each engine role accepts: model kinds (first = the main one), Decisions API models
            "role_rules": {r: {"kinds": list(ROLE_KINDS[r]), "decisions_api": r in DECISIONS_API_ROLES} for r in ENGINE_ROLES}}


@router.get("/api/models")
def get_models() -> dict:
    return _models_view()


class ModelsUpdate(BaseModel):
    models: list[ModelProfile]


@router.put("/api/models")
def put_models(body: ModelsUpdate, request: Request) -> dict:
    try:
        storage.save_models(body.models)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    runtime(request).forget()
    return _models_view()


@router.put("/api/models/keys")
def put_model_keys(body: dict[str, str | None], request: Request) -> dict:
    storage.save_model_secrets(body)
    runtime(request).forget()
    return _models_view()
