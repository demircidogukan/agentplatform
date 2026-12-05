"""Agent Studio backend: projects, validation and the chat API.

    uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
load_dotenv(Path(__file__).resolve().parents[2] / "env")  # the repo-level key file

from . import conversations, knowledge, storage, testing, tool_spec  # noqa: E402
from .compiler.build import CompileError  # noqa: E402
from .compiler.tools import list_mcp_tools, params_from_schema, run_python  # noqa: E402
from .compiler.validate import has_errors, validate  # noqa: E402
from .conversations import ConversationService  # noqa: E402
from .runtime.models import ENGINE_ROLES, ModelError, builtin_defaults  # noqa: E402
from .runtime.runner import Runtime, _starting_values  # noqa: E402
from .schema import McpServer, ModelProfile, Project  # noqa: E402

PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "")
log = logging.getLogger("agent_studio")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    storage.DATA.mkdir(parents=True, exist_ok=True)
    storage.migrate_project_models()
    async with AsyncSqliteSaver.from_conn_string(str(storage.CHECKPOINTS)) as saver:
        app.state.runtime = Runtime(saver)
        app.state.convs = ConversationService(app.state.runtime)
        app.state.tests = testing.TestRunner(app.state.convs)
        yield


app = FastAPI(title="Agent Studio", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def convs(request: Request) -> ConversationService:
    return request.app.state.convs


def _project(project_id: str) -> Project:
    try:
        return storage.load_project(project_id)
    except storage.NotFound:
        raise HTTPException(404, f"Project '{project_id}' not found")


# ── projects ──────────────────────────────────────────────────────────────────

class NewProject(BaseModel):
    name: str
    interactive: bool = True


@app.get("/api/projects")
def list_projects() -> list[dict]:
    return storage.list_projects()


@app.post("/api/projects")
def create_project(body: NewProject) -> dict:
    return storage.new_project(body.name.strip() or "Untitled", body.interactive).model_dump(mode="json")


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    return _project(project_id).model_dump(mode="json")


@app.put("/api/projects/{project_id}")
def save_project(project_id: str, body: Project, request: Request) -> dict:
    if body.id != project_id:
        raise HTTPException(400, "Project id does not match the URL")
    _project(project_id)
    saved = storage.save_project(body)
    runtime(request).forget(project_id)
    return {"project": saved.model_dump(mode="json"), "issues": [i.model_dump() for i in validate(saved)]}


@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict:
    _project(project_id)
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


@app.post("/api/projects/{project_id}/validate")
def validate_project(project_id: str, body: Project | None = None) -> dict:
    project = body or _project(project_id)
    return {"issues": [i.model_dump() for i in validate(project)]}


# ── the shared model list ─────────────────────────────────────────────────────

def _models_view() -> dict:
    keys = storage.load_model_secrets()
    return {"models": [m.model_dump(mode="json") for m in storage.load_models()],
            "keys": {k: True for k in keys},  # which models have a key; keys never leave the server
            "server_key": bool(os.environ.get("OPENROUTER_API_KEY")),
            "roles": list(ENGINE_ROLES), "builtin": builtin_defaults()}


@app.get("/api/models")
def get_models() -> dict:
    return _models_view()


class ModelsUpdate(BaseModel):
    models: list[ModelProfile]


@app.put("/api/models")
def put_models(body: ModelsUpdate, request: Request) -> dict:
    try:
        storage.save_models(body.models)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    runtime(request).forget()
    return _models_view()


@app.put("/api/models/keys")
def put_model_keys(body: dict[str, str | None], request: Request) -> dict:
    storage.save_model_secrets(body)
    runtime(request).forget()
    return _models_view()


# ── knowledge bases ───────────────────────────────────────────────────────────

@app.get("/api/kb-format")
def kb_format() -> dict:
    return {"rules": knowledge.FORMAT_RULES, "json": knowledge.EXAMPLE_JSON, "csv": knowledge.EXAMPLE_CSV,
            "qdrant": knowledge.qdrant_ok(), "qdrant_url": knowledge.QDRANT_URL}


@app.get("/api/projects/{project_id}/kbs")
def list_kbs(project_id: str) -> list[dict]:
    _project(project_id)
    return knowledge.list_kbs(project_id)


class NewKb(BaseModel):
    name: str
    embedding_model: str | None = None
    description: str = ""


@app.post("/api/projects/{project_id}/kbs")
def create_kb(project_id: str, body: NewKb) -> dict:
    _project(project_id)
    return knowledge.create_kb(project_id, body.name.strip(), body.embedding_model, body.description)


@app.patch("/api/projects/{project_id}/kbs/{kb_id}")
def update_kb(project_id: str, kb_id: str, body: dict[str, Any]) -> dict:
    _project(project_id)
    try:
        return knowledge.update_kb(project_id, kb_id, body)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except StopIteration:
        raise HTTPException(404, "Knowledge base not found")


@app.delete("/api/projects/{project_id}/kbs/{kb_id}")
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


@app.post("/api/projects/{project_id}/kbs/{kb_id}/import")
def import_kb(project_id: str, kb_id: str, body: KbImport) -> dict:
    try:
        records = knowledge.parse_file(body.filename, body.content)
        return knowledge.import_records(project_id, kb_id, records, body.mode)
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except StopIteration:
        raise HTTPException(404, "Knowledge base not found")
    except Exception as exc:
        raise HTTPException(502, f"Import failed ({type(exc).__name__}): {exc}"[:400])


@app.get("/api/projects/{project_id}/kbs/{kb_id}/records")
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


@app.post("/api/projects/{project_id}/kbs/{kb_id}/search")
def search_kb(project_id: str, kb_id: str, body: KbSearch) -> dict:
    try:
        kb = knowledge.get_kb(project_id, kb_id)
        return {"results": knowledge.search(kb, body.query, body.filters, body.top_k, body.threshold)}
    except KeyError:
        raise HTTPException(404, "Knowledge base not found")
    except knowledge.KnowledgeError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Search failed ({type(exc).__name__}): {exc}"[:400])


# ── tool helpers (MCP discovery, trying a Python tool) ────────────────────────

@app.post("/api/mcp/tools")
async def mcp_tools(body: McpServer) -> dict:
    try:
        tools = await list_mcp_tools(body)
    except Exception as exc:
        raise HTTPException(400, f"Could not reach the MCP server: {type(exc).__name__}: {exc}"[:500])
    return {"tools": [{**t, "parameters": params_from_schema(t["input_schema"])} for t in tools]}


class PythonTry(BaseModel):
    code: str
    args: dict[str, Any] = {}
    state: dict[str, Any] = {}
    timeout: float = 20


@app.post("/api/tools/python/try")
async def try_python(body: PythonTry) -> dict:
    import asyncio

    started = time.perf_counter()
    try:
        result = await asyncio.to_thread(run_python, body.code, body.args, body.state, body.timeout)
        return {"ok": True, "result": result, "ms": round((time.perf_counter() - started) * 1000)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:800]}


# ── chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str | None = None
    state: dict[str, Any] | None = None  # variable overrides for a new conversation
    trace_id: str | None = None
    stream: bool = False


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/v1/agents/{project_id}/chat")
async def chat(project_id: str, body: ChatRequest, request: Request,
               x_trace_id: str | None = Header(default=None), x_source: str | None = Header(default=None)):
    project = _project(project_id)
    source = "chat" if x_source == "studio" else "api"
    events = convs(request).turn(project, conversation_id=body.conversation_id, message=body.message,
                                 state=body.state, trace_id=body.trace_id or x_trace_id, source=source,
                                 label="test chat" if source == "chat" else "")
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


@app.get("/api/v1/agents/{project_id}/conversations/{conversation_id}")
async def conversation(project_id: str, conversation_id: str, request: Request) -> dict:
    try:
        found = await runtime(request).history(_project(project_id), conversation_id)
    except CompileError as exc:
        raise HTTPException(422, f"The flow has errors: {exc}"[:600])
    except ModelError as exc:
        raise HTTPException(422, str(exc)[:600])
    if found is None:
        raise HTTPException(404, "Conversation not found")
    return found


# ── API page, tool contracts ──────────────────────────────────────────────────

@app.get("/api/projects/{project_id}/api-info")
def api_info(project_id: str) -> dict:
    project = _project(project_id)
    entry = next((n for n in project.flow.nodes if n.type == "state"), None)
    return {"base_url": PUBLIC_BASE_URL, "path": f"/api/v1/agents/{project_id}/chat",
            "history_path": f"/api/v1/agents/{project_id}/conversations/{{conversation_id}}",
            "interactive": project.interactive,
            "variables": (entry.data.get("variables") if entry else []) or [], "state": _starting_values(project)}


@app.get("/api/projects/{project_id}/tool-api")
def tool_api(project_id: str, format: str = "summary"):
    """The API contract the mock tools imply: a summary for the page, or a download
    (`json` / `yaml` = OpenAPI 3.1, `md` = a hand-over document)."""
    project = _project(project_id).model_dump(mode="json")
    if format == "summary":
        return {"tools": tool_spec.analyze(project)}
    if format == "json":
        body, media, ext = json.dumps(tool_spec.openapi(project), ensure_ascii=False, indent=2), "application/json", "openapi.json"
    elif format == "yaml":
        import yaml

        body = yaml.safe_dump(tool_spec.openapi(project), allow_unicode=True, sort_keys=False, width=120)
        media, ext = "application/yaml", "openapi.yaml"
    elif format == "md":
        body, media, ext = tool_spec.markdown(project), "text/markdown", "md"
    else:
        raise HTTPException(400, "format must be summary, json, yaml or md")
    return Response(body, media_type=f"{media}; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{project_id}-tools.{ext}"'})


# ── request log ───────────────────────────────────────────────────────────────

@app.get("/api/projects/{project_id}/requests")
def list_requests(project_id: str, trace_id: str = "", conversation_id: str = "", q: str = "", source: str = "",
                  status: str = "", date_from: str = "", date_to: str = "", limit: int = 100, offset: int = 0) -> dict:
    _project(project_id)
    return conversations.list_requests(project_id, trace_id=trace_id, conversation_id=conversation_id, q=q,
                                       source=source, status=status, date_from=date_from, date_to=date_to,
                                       limit=min(limit, 500), offset=offset)


@app.get("/api/projects/{project_id}/conversations/{conversation_id}")
def conversation_log(project_id: str, conversation_id: str) -> dict:
    found = conversations.conversation_log(project_id, conversation_id)
    if found is None:
        raise HTTPException(404, "No requests for this conversation")
    return found


# ── scenario tests ────────────────────────────────────────────────────────────

@app.get("/api/projects/{project_id}/tests")
def get_tests(project_id: str) -> dict:
    project = _project(project_id)
    entry = next((n for n in project.flow.nodes if n.type == "state"), None)
    return {**testing.load_suite(project_id), "ops": testing.OPS,
            "variables": (entry.data.get("variables") if entry else []) or []}


class SuiteUpdate(BaseModel):
    settings: dict[str, Any] = {}
    scenarios: list[dict[str, Any]] = []


@app.put("/api/projects/{project_id}/tests")
def put_tests(project_id: str, body: SuiteUpdate) -> dict:
    _project(project_id)
    testing.save_suite(project_id, {"settings": body.settings, "scenarios": body.scenarios})
    return get_tests(project_id)


class RunRequest(BaseModel):
    scenario_ids: list[str] = []


@app.post("/api/projects/{project_id}/tests/run")
async def run_tests(project_id: str, body: RunRequest, request: Request) -> dict:
    project = _project(project_id)
    suite = testing.load_suite(project_id)
    s = suite["settings"]
    picked = [sc for sc in suite["scenarios"] if not body.scenario_ids or sc["id"] in body.scenario_ids]
    needs_llm = any(sc.get("mode") != "scripted" or sc.get("criteria") for sc in picked)
    if needs_llm and not (s["tester_model"] or s["judge_model"] or any(sc.get("tester_model") for sc in picked)):
        raise HTTPException(400, "Pick a tester model first (⚙ Tester model): LLM customers and expectations need one.")
    issues = validate(project)
    if has_errors(issues):
        raise HTTPException(422, "The flow has problems: " + "; ".join(i.message for i in issues if i.level == "error")[:400])
    try:
        return request.app.state.tests.start(project_id, body.scenario_ids or None, str(project.updated_at))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/projects/{project_id}/tests/runs")
def list_runs(project_id: str, request: Request) -> list[dict]:
    _project(project_id)
    return [{k: r.get(k) for k in ("id", "started", "finished", "status", "summary", "flow_version")}
            | {"count": len(r["results"]), "names": [x["name"] for x in r["results"]]}
            for r in request.app.state.tests.runs(project_id)]


@app.get("/api/projects/{project_id}/tests/runs/{run_id}")
def get_run(project_id: str, run_id: str, request: Request) -> dict:
    run = request.app.state.tests.get(project_id, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    return run
