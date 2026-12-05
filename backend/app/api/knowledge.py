"""Knowledge bases: CRUD, file import, record preview and search (Qdrant)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import knowledge
from .deps import project_or_404

router = APIRouter()


@router.get("/api/kb-format")
def kb_format() -> dict:
    return {"rules": knowledge.FORMAT_RULES, "json": knowledge.EXAMPLE_JSON, "csv": knowledge.EXAMPLE_CSV,
            "qdrant": knowledge.qdrant_ok(), "qdrant_url": knowledge.QDRANT_URL}


@router.get("/api/projects/{project_id}/kbs")
def list_kbs(project_id: str) -> list[dict]:
    project_or_404(project_id)
    return knowledge.list_kbs(project_id)


class NewKb(BaseModel):
    name: str
    embedding_model: str | None = None
    description: str = ""


@router.post("/api/projects/{project_id}/kbs")
def create_kb(project_id: str, body: NewKb) -> dict:
    project_or_404(project_id)
    return knowledge.create_kb(project_id, body.name.strip(), body.embedding_model, body.description)


@router.patch("/api/projects/{project_id}/kbs/{kb_id}")
def update_kb(project_id: str, kb_id: str, body: dict[str, Any]) -> dict:
    project_or_404(project_id)
    try:
        return knowledge.update_kb(project_id, kb_id, body)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except StopIteration:
        raise HTTPException(404, "Knowledge base not found")


@router.delete("/api/projects/{project_id}/kbs/{kb_id}")
def delete_kb(project_id: str, kb_id: str) -> dict:
    try:
        knowledge.delete_kb(project_id, kb_id)
    except KeyError:
        raise HTTPException(404, "Knowledge base not found")
    return {"ok": True}


class KbImport(BaseModel):
    filename: str
    content: str
    mode: str = "replace"


@router.post("/api/projects/{project_id}/kbs/{kb_id}/import")
async def import_kb(project_id: str, kb_id: str, body: KbImport) -> dict:
    try:
        records = knowledge.parse_file(body.filename, body.content)
        return await knowledge.import_records(project_id, kb_id, records, body.mode)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except StopIteration:
        raise HTTPException(404, "Knowledge base not found")
    except Exception as exc:
        raise HTTPException(502, f"Import failed ({type(exc).__name__}): {exc}"[:400])


@router.get("/api/projects/{project_id}/kbs/{kb_id}/records")
def kb_records(project_id: str, kb_id: str, limit: int = 50) -> list[dict]:
    try:
        return knowledge.preview(project_id, kb_id, limit)
    except KeyError:
        raise HTTPException(404, "Knowledge base not found")
    except Exception as exc:
        raise HTTPException(502, f"Qdrant: {exc}"[:300])


class KbSearch(BaseModel):
    query: str
    filters: list[dict] = []
    top_k: int = 5
    threshold: float = 0


@router.post("/api/projects/{project_id}/kbs/{kb_id}/search")
async def search_kb(project_id: str, kb_id: str, body: KbSearch) -> dict:
    try:
        kb = knowledge.get_kb(project_id, kb_id)
        return {"results": await knowledge.search(kb, body.query, body.filters, body.top_k, body.threshold)}
    except KeyError:
        raise HTTPException(404, "Knowledge base not found")
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Search failed ({type(exc).__name__}): {exc}"[:400])
