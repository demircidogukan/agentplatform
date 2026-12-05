"""Knowledge bases: Q&A records in Qdrant. Each base is also a search tool that agents can add
(a tool box of kind "knowledge"): its tool name, description and search defaults live here.

File format (fixed):
  * `question` (required, text)   what a customer might ask
  * `answer`   (required, text)   the answer the agent may use
  * `id`       (optional)         stable id; importing the same id again updates the record
  * any other field / column      a filterable payload field (text, number or true/false)

  JSON: a list of objects, or {"records": [...]}.
  CSV : a header row with the same names; UTF-8, comma or semicolon separated.

Each knowledge base names an embedding model from the shared model list. Changing it
needs a re-import (vectors of different models don't mix).
Metadata: data/kbs/<project>.json. Vectors: Qdrant at QDRANT_URL (default localhost:6333).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import secrets as _secrets
import unicodedata
import uuid
from datetime import datetime
from typing import Any

import httpx

from instruction_engine import LLMClient, ModelRoutes, Route

from . import migrations, storage
from .runtime.models import Models

QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
RESERVED = {"question", "answer", "id"}
FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
KB_DIR = storage.KBS

FORMAT_RULES = [
    "question (required): what a customer might ask",
    "answer (required): the answer the agent may use",
    "id (optional): importing the same id again updates the record",
    "every other field becomes a filter field (text, number or true/false)",
    "JSON: a list of objects or {\"records\": [...]}; CSV: a header row, comma or semicolon",
]
EXAMPLE_JSON = json.dumps([
    {"id": "faq-1", "question": "I lost my card, what should I do?",
     "answer": "You can block your card right away from the mobile app.", "category": "card", "segment": "retail"},
    {"id": "faq-2", "question": "What is the interest rate on business loans?",
     "answer": "Please contact your corporate relationship manager for current rates.", "category": "loan", "segment": "corporate"},
], ensure_ascii=False, indent=2)
EXAMPLE_CSV = (
    "id,question,answer,category,segment\n"
    "faq-1,\"I lost my card, what should I do?\",You can block your card right away from the mobile app.,card,retail\n"
    "faq-2,What is the interest rate on business loans?,Please contact your corporate relationship manager for current rates.,loan,corporate\n"
)


class KnowledgeError(ValueError):
    pass


def client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=QDRANT_URL, timeout=30, check_compatibility=False)


def qdrant_ok() -> bool:
    try:
        return httpx.get(f"{QDRANT_URL}/collections", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


# ── embeddings ───────────────────────────────────────────────────────────────

def _target(kb: dict, models: Models | None = None) -> dict:
    models = models or Models()
    model_id = kb.get("embedding_model")
    if not model_id:
        raise KnowledgeError(f"Knowledge base '{kb['name']}' has no embedding model: pick one in Knowledge")
    try:
        route = models.route(model_id, f"Knowledge base '{kb['name']}'")
    except ValueError as exc:
        raise KnowledgeError(str(exc)) from exc
    return {"url": (route.base_url or "").rstrip("/"), "model": route.model, "key": route.api_key, "id": model_id}


async def embed(texts: list[str], target: dict) -> list[list[float]]:
    """Through the engine's embedding client (one HTTP pool, retries on 429/5xx)."""
    route = Route(model=target["model"], base_url=target["url"], api_key=target.get("key"))
    try:
        return await LLMClient(ModelRoutes(embedding=route)).embed(texts, route_name="knowledge")
    except httpx.HTTPStatusError as exc:
        r = exc.response
        raise KnowledgeError(f"Embedding request failed ({r.status_code}) at {target['url']}: {r.text[:200]}") from exc


def _signature(target: dict) -> str:
    return f"{target['url']}|{target['model']}"


# ── metadata ─────────────────────────────────────────────────────────────────

def _meta_path(project_id: str):
    KB_DIR.mkdir(parents=True, exist_ok=True)
    return KB_DIR / f"{project_id}.json"


def _tool_name(name: str, taken: set[str]) -> str:
    """'Ürün SSS' -> 'search_urun_sss', numbered if another base has it."""
    plain = unicodedata.normalize("NFKD", name.replace("ı", "i")).encode("ascii", "ignore").decode()
    base = "search_" + (re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")[:50] or "knowledge")
    out, i = base, 2
    while out in taken:
        out, i = f"{base}_{i}", i + 1
    return out


def list_kbs(project_id: str) -> list[dict]:
    kbs = storage.read_json(_meta_path(project_id), [])
    return migrations.upgrade_kbs(kbs, _tool_name)


def _save_kbs(project_id: str, kbs: list[dict]) -> None:
    storage.write_json(_meta_path(project_id), kbs, indent=2)


def _locked(project_id: str):
    """Hold around a read-modify-write of a project's knowledge-base list."""
    return storage.path_lock(_meta_path(project_id))


def get_kb(project_id: str, kb_id: str) -> dict:
    for kb in list_kbs(project_id):
        if kb["id"] == kb_id:
            return kb
    raise KeyError(kb_id)


def create_kb(project_id: str, name: str, embedding_model: str | None = None, description: str = "") -> dict:
    kb_id = f"kb-{_secrets.token_hex(3)}"
    name = name or "Knowledge base"
    with _locked(project_id):
        kbs = list_kbs(project_id)
        kb = {"id": kb_id, "name": name, "description": description,
              "tool_name": _tool_name(name, {k["tool_name"] for k in kbs}), "top_k": 3, "threshold": 0.3,
              "collection": f"{project_id}--{kb_id}", "count": 0, "fields": {},
              "embedding_model": embedding_model or "", "updated_at": datetime.now().isoformat(timespec="seconds")}
        _save_kbs(project_id, kbs + [kb])
    return kb


def update_kb(project_id: str, kb_id: str, patch: dict) -> dict:
    with _locked(project_id):
        return _update_kb(project_id, kb_id, patch)


def _update_kb(project_id: str, kb_id: str, patch: dict) -> dict:
    kbs = list_kbs(project_id)
    kb = next(k for k in kbs if k["id"] == kb_id)
    tool_name = patch.get("tool_name")
    if tool_name is not None:
        if not FIELD_NAME.match(str(tool_name)):
            raise KnowledgeError("Tool name must be letters, digits and _, not starting with a digit.")
        if any(k["tool_name"] == tool_name and k["id"] != kb_id for k in kbs):
            raise KnowledgeError(f"Another knowledge base already uses the tool name '{tool_name}'.")
    for key in ("name", "description", "embedding_model", "tool_name"):
        if key in patch and patch[key] is not None:
            kb[key] = patch[key]
    try:
        if patch.get("top_k") is not None:
            kb["top_k"] = min(20, max(1, int(patch["top_k"])))
        if patch.get("threshold") is not None:
            kb["threshold"] = min(1.0, max(0.0, float(patch["threshold"])))
    except (TypeError, ValueError):
        raise KnowledgeError("Results and minimum similarity must be numbers.")
    _save_kbs(project_id, kbs)
    return kb


def delete_kb(project_id: str, kb_id: str) -> None:
    kb = get_kb(project_id, kb_id)
    try:
        client().delete_collection(kb["collection"])
    except Exception:
        pass
    with _locked(project_id):
        _save_kbs(project_id, [k for k in list_kbs(project_id) if k["id"] != kb_id])


def delete_project_kbs(project_id: str) -> None:
    for kb in list_kbs(project_id):
        delete_kb(project_id, kb["id"])
    _meta_path(project_id).unlink(missing_ok=True)


# ── import ───────────────────────────────────────────────────────────────────

def _coerce(value: str) -> Any:
    v = value.strip()
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d+", v):
        return float(v)
    return v


def parse_file(filename: str, content: str) -> list[dict]:
    """Parse and check a file. Raises KnowledgeError with a readable, record-specific message."""
    content = content.lstrip("﻿")
    if filename.lower().endswith(".json"):
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise KnowledgeError(f"Could not read JSON (line {e.lineno}): {e.msg}")
        if isinstance(data, dict):
            data = data.get("records")
        if not isinstance(data, list):
            raise KnowledgeError("JSON must be a list or {\"records\": [...]}.")
        rows = data
    elif filename.lower().endswith(".csv"):
        sample = content[:2000]
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
        rows = [{k.strip(): _coerce(v or "") if k.strip() not in RESERVED else (v or "").strip()
                 for k, v in r.items() if k} for r in reader]
    else:
        raise KnowledgeError("Only .json or .csv files can be imported.")

    records = []
    for i, row in enumerate(rows, 1):
        where = f"Record {i}"
        if not isinstance(row, dict):
            raise KnowledgeError(f"{where} is not an object.")
        q, a = str(row.get("question") or "").strip(), str(row.get("answer") or "").strip()
        if not q or not a:
            raise KnowledgeError(f"{where}: 'question' and 'answer' are required.")
        fields = {}
        for k, v in row.items():
            if k in RESERVED or v is None or v == "":
                continue
            if not FIELD_NAME.match(k):
                raise KnowledgeError(f"{where}: invalid field name '{k}' (use letters, digits, _).")
            if isinstance(v, (dict, list)):
                raise KnowledgeError(f"{where}: field '{k}' must be a single value (text, number, true/false).")
            fields[k] = v
        records.append({"id": str(row.get("id") or "").strip() or None, "question": q, "answer": a, "fields": fields})
    if not records:
        raise KnowledgeError("The file has no records.")
    return records


def _field_type(values: list[Any]) -> str:
    if all(isinstance(v, bool) for v in values):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "number"
    return "text"


async def import_records(project_id: str, kb_id: str, records: list[dict], mode: str) -> dict:
    # The embedding and Qdrant work runs unlocked on a copy; only the fields an import
    # changes are merged back at the end, so edits made meanwhile are kept.
    kb = next(k for k in list_kbs(project_id) if k["id"] == kb_id)
    target = _target(kb)
    vectors = await embed([f"{r['question']}\n{r['answer']}" for r in records], target)
    return await asyncio.to_thread(_store, project_id, kb_id, kb, records, vectors, _signature(target), mode)


def _store(project_id: str, kb_id: str, kb: dict, records: list[dict], vectors: list[list[float]],
           sig: str, mode: str) -> dict:
    """The Qdrant part of an import (blocking client), then the merge into kbs.json."""
    from qdrant_client import models

    schema = {"text": models.PayloadSchemaType.KEYWORD, "integer": models.PayloadSchemaType.INTEGER,
              "number": models.PayloadSchemaType.FLOAT, "boolean": models.PayloadSchemaType.BOOL}
    qc = client()
    exists = qc.collection_exists(kb["collection"])
    if mode != "replace" and exists and kb.get("embedding") and kb["embedding"] != sig:
        raise KnowledgeError("This knowledge base was built with a different embedding model. Import with 'Replace all records'.")
    if mode == "replace" or not exists:
        if exists:
            qc.delete_collection(kb["collection"])
        qc.create_collection(kb["collection"], vectors_config=models.VectorParams(
            size=len(vectors[0]) if vectors else 1, distance=models.Distance.COSINE))
        kb["fields"] = {}
    kb["embedding"] = sig
    points = []
    for r, vec in zip(records, vectors):
        key = r["id"] or r["question"]
        points.append(models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{kb['collection']}/{key}")), vector=vec,
            payload={"question": r["question"], "answer": r["answer"], "record_id": r["id"], **r["fields"]}))
    qc.upsert(kb["collection"], points=points, wait=True)

    seen: dict[str, list] = {}
    for r in records:
        for k, v in r["fields"].items():
            seen.setdefault(k, []).append(v)
    for k, values in seen.items():
        old = kb["fields"].get(k, {})
        ftype = _field_type(values + old.get("values", []))
        samples = sorted({str(v) for v in values} | set(map(str, old.get("values", []))))[:25]
        kb["fields"][k] = {"type": ftype, "values": samples}
        qc.create_payload_index(kb["collection"], field_name=k, field_schema=schema[ftype], wait=True)

    kb["count"] = qc.count(kb["collection"], exact=True).count
    kb["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with _locked(project_id):
        kbs = list_kbs(project_id)
        current = next(k for k in kbs if k["id"] == kb_id)  # StopIteration: deleted meanwhile
        current.update({k: kb[k] for k in ("fields", "embedding", "count", "updated_at")})
        _save_kbs(project_id, kbs)
    return current


def preview(project_id: str, kb_id: str, limit: int = 50) -> list[dict]:
    kb = get_kb(project_id, kb_id)
    qc = client()
    if not qc.collection_exists(kb["collection"]):
        return []
    points, _ = qc.scroll(kb["collection"], limit=limit, with_payload=True, with_vectors=False)
    return [p.payload for p in points]


# ── search ───────────────────────────────────────────────────────────────────

def _cast(value: Any, ftype: str) -> Any:
    if ftype == "integer":
        return int(float(value))
    if ftype == "number":
        return float(value)
    if ftype == "boolean":
        return str(value).strip().lower() in ("true", "1", "evet", "yes")
    return str(value)


def build_filter(filters: list[dict], fields: dict):
    """filters: [{field, op, value}] with value already rendered to text."""
    from qdrant_client import models

    must, must_not = [], []
    for f in filters:
        field, op, raw = f.get("field"), f.get("op", "eq"), f.get("value")
        if not field or raw is None or str(raw).strip() == "":
            continue  # an empty value (e.g. a variable not set yet) skips the filter
        ftype = fields.get(field, {}).get("type", "text")
        if op in ("in", "not_in"):
            vals = [_cast(v.strip(), ftype) for v in str(raw).split(",") if v.strip()]
            cond = models.FieldCondition(key=field, match=models.MatchAny(any=vals))
            (must if op == "in" else must_not).append(cond)
        elif op in ("gt", "gte", "lt", "lte"):
            must.append(models.FieldCondition(key=field, range=models.Range(**{op: float(raw)})))
        else:
            cond = models.FieldCondition(key=field, match=models.MatchValue(value=_cast(raw, ftype)))
            (must if op == "eq" else must_not).append(cond)
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


async def search(kb: dict, query: str, filters: list[dict], top_k: int = 3, threshold: float = 0.3,
                 models: Models | None = None) -> list[dict]:
    target = _target(kb, models)
    qc = client()
    if not await asyncio.to_thread(qc.collection_exists, kb["collection"]):
        return []
    if kb.get("embedding") and kb["embedding"] != _signature(target):
        raise KnowledgeError(f"'{kb['name']}' was imported with another embedding model; import it again.")
    vec = (await embed([query], target))[0]
    res = await asyncio.to_thread(qc.query_points, kb["collection"], query=vec, limit=int(top_k or 3),
                                  query_filter=build_filter(filters, kb.get("fields", {})),
                                  score_threshold=float(threshold or 0), with_payload=True)
    out = []
    for pt in res.points:
        payload = dict(pt.payload or {})
        payload.pop("record_id", None)
        out.append({**payload, "score": round(pt.score, 3)})
    return out
