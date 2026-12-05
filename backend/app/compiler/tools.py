"""Tool and Knowledge boxes → LangChain tools.

Tool kinds:
  mock    responses checked top to bottom; the first whose `when` holds is returned
          (rendered with Jinja) and its variable updates are applied
  http    calls an HTTP endpoint (URL, headers, query and body are Jinja over args + state)
  python  runs `def run(args, state)` in a separate Python process
  mcp     calls one tool of an MCP server (streamable HTTP, SSE or stdio)
For http / python / mcp, `output` (Jinja over `result`) is what the model sees, and the
variable updates may read `result`.

A Knowledge box in "tool" mode becomes a search tool over its knowledge base.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import Field, create_model

from instruction_engine import events

from ..schema import KnowledgeData, McpServer, ToolData, ToolParam
from ..templating import base_context, evaluate, render
from .state import apply_updates

RESERVED_PARAMS = {"state", "tool_call_id"}


class ToolFailed(RuntimeError):
    """The tool ran but its service answered with an error: the model sees the message."""
_PY_TYPES: dict[str, Any] = {"string": str, "number": float, "integer": int, "boolean": bool, "json": Any}


def _args_model(name: str, parameters: list[ToolParam]):
    fields: dict[str, Any] = {}
    for p in parameters:
        typ: Any = Literal[tuple(p.enum)] if p.enum else _PY_TYPES.get(p.type, str)  # type: ignore[valid-type]
        if p.required:
            fields[p.name] = (typ, Field(..., description=p.description or None))
        else:
            fields[p.name] = (Optional[typ], Field(None, description=p.description or None))
    fields["state"] = (Annotated[dict, InjectedState], ...)
    fields["tool_call_id"] = (Annotated[str, InjectedToolCallId], ...)
    return create_model(f"{name}_args", **fields)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


# ── mock ─────────────────────────────────────────────────────────────────────

def _mock_runner(data: ToolData, var_types: dict[str, str]):
    async def run(args: dict[str, Any], current: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        ctx = base_context(current, args=args)
        chosen = None
        for i, case in enumerate(data.cases):
            try:
                ok = bool(evaluate(case.when, ctx)) if case.when.strip() else True
            except Exception as exc:
                events.emit("warning", where="mock_tool", tool=data.name, case=case.label or i + 1, error=str(exc))
                ok = False
            if ok:
                chosen = case
                break
        if chosen is None:
            return json.dumps({"error": "No response of this tool matches these inputs."}), {}, {"case": None}
        updates = apply_updates(chosen.set_state, current, var_types, args)
        output = render(chosen.output, base_context({**current, **updates}, args=args))
        return output, updates, {"case": chosen.label}

    return run


# ── http ─────────────────────────────────────────────────────────────────────

async def call_http(data: ToolData, args: dict[str, Any], current: dict[str, Any]) -> Any:
    import httpx

    cfg = data.http
    ctx = base_context(current, args=args)
    url = render(cfg.url, ctx).strip()
    if not url:
        raise ValueError("The HTTP tool has no URL")
    headers = {h.name: render(h.value, ctx) for h in cfg.headers if h.name}
    params = {q.name: render(q.value, ctx) for q in cfg.query if q.name}
    kwargs: dict[str, Any] = {"headers": headers, "params": params}
    if cfg.method != "GET" and cfg.body.strip():
        body = render(cfg.body, ctx)
        parsed = _parse(body)
        if isinstance(parsed, (dict, list)):
            kwargs["json"] = parsed
        else:
            kwargs["content"] = body
    async with httpx.AsyncClient(timeout=cfg.timeout) as client:
        r = await client.request(cfg.method, url, **kwargs)
    result = _parse(r.text)
    if r.status_code >= 400:
        raise ToolFailed(f"HTTP {r.status_code}: {_text(result)[:400]}")
    return result


# ── python ───────────────────────────────────────────────────────────────────

_WRAPPER = r'''
import asyncio, inspect, json, sys
code_path, out_path = sys.argv[1], sys.argv[2]
payload = json.loads(sys.stdin.read() or "{}")
ns = {"__name__": "tool"}
exec(compile(open(code_path, encoding="utf-8").read(), "tool.py", "exec"), ns)
if "run" not in ns:
    raise SystemExit("The code must define run(args, state)")
res = ns["run"](payload.get("args") or {}, payload.get("state") or {})
if inspect.isawaitable(res):
    res = asyncio.run(res)
open(out_path, "w", encoding="utf-8").write(json.dumps({"result": res}, ensure_ascii=False, default=str))
'''


def run_python(code: str, args: dict[str, Any], state: dict[str, Any], timeout: float = 20) -> Any:
    """Runs the code in a fresh Python process (same interpreter); returns run()'s result."""
    with tempfile.TemporaryDirectory(prefix="tool-") as tmp:
        code_path, out_path, wrapper = Path(tmp, "tool.py"), Path(tmp, "out.json"), Path(tmp, "wrapper.py")
        code_path.write_text(code, encoding="utf-8")
        wrapper.write_text(_WRAPPER, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(wrapper), str(code_path), str(out_path)],
                                  input=json.dumps({"args": args, "state": state}, default=str),
                                  capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"The Python tool took longer than {timeout:g} s")
        if proc.returncode != 0 or not out_path.exists():
            err = (proc.stderr or proc.stdout or "no output").strip().splitlines()
            raise RuntimeError(" / ".join(err[-3:])[:600])
        return json.loads(out_path.read_text(encoding="utf-8"))["result"]


# ── mcp ──────────────────────────────────────────────────────────────────────

class _McpSession:
    def __init__(self, server: McpServer, ctx: dict[str, Any] | None = None) -> None:
        self.server = server
        self.ctx = ctx or base_context({})
        self._stack = None

    async def __aenter__(self):
        from contextlib import AsyncExitStack

        from mcp import ClientSession

        s = self.server
        self._stack = AsyncExitStack()
        headers = {h.name: render(h.value, self.ctx) for h in s.headers if h.name}
        if s.transport == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            if not s.command.strip():
                raise ValueError("The MCP server needs a command")
            params = StdioServerParameters(command=s.command, args=list(s.args),
                                           env={e.name: render(e.value, self.ctx) for e in s.env if e.name} or None)
            read, write = await self._stack.enter_async_context(stdio_client(params))
        elif s.transport == "sse":
            from mcp.client.sse import sse_client

            read, write = await self._stack.enter_async_context(sse_client(s.url, headers=headers or None))
        else:
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client

            if not s.url.strip():
                raise ValueError("The MCP server needs a URL")
            http = await self._stack.enter_async_context(create_mcp_http_client(headers=headers or None))
            read, write = await self._stack.enter_async_context(streamable_http_client(s.url, http_client=http))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return session

    async def __aexit__(self, *exc):
        await self._stack.aclose()


async def list_mcp_tools(server: McpServer) -> list[dict[str, Any]]:
    async with _McpSession(server) as session:
        result = await session.list_tools()
    return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema or {}}
            for t in result.tools]


def params_from_schema(schema: dict[str, Any]) -> list[dict[str, Any]]:
    """An MCP tool's JSON schema → the studio's input rows."""
    kinds = {"string": "string", "number": "number", "integer": "integer", "boolean": "boolean"}
    required = set(schema.get("required") or [])
    out = []
    for name, spec in (schema.get("properties") or {}).items():
        out.append({"name": name, "type": kinds.get(spec.get("type"), "json"), "description": spec.get("description", ""),
                    "required": name in required, "enum": spec.get("enum")})
    return out


async def call_mcp(data: ToolData, args: dict[str, Any], current: dict[str, Any]) -> Any:
    async with _McpSession(data.server, base_context(current, args=args)) as session:
        res = await session.call_tool(data.mcp_tool or data.name, {k: v for k, v in args.items() if v is not None})
    structured = getattr(res, "structured_content", None)
    if structured is not None:
        result: Any = structured
    else:
        texts = [getattr(c, "text", None) for c in getattr(res, "content", []) or []]
        joined = "\n".join(t for t in texts if t)
        result = _parse(joined) if joined else None
    if getattr(res, "is_error", False):
        raise ToolFailed(_text(result)[:500])
    return result


# ── one LangChain tool per box ───────────────────────────────────────────────

def _external_runner(data: ToolData, var_types: dict[str, str]):
    async def run(args: dict[str, Any], current: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        if data.kind == "http":
            result = await call_http(data, args, current)
        elif data.kind == "python":
            result = await asyncio.to_thread(run_python, data.code, args, current, data.timeout)
        else:
            result = await call_mcp(data, args, current)
        updates = apply_updates(data.set_state, current, var_types, args, result=result)
        output = render(data.output, base_context({**current, **updates}, args=args, result=result)) if data.output.strip() else _text(result)
        return output, updates, {"kind": data.kind}

    return run


def build_tool(data: ToolData, var_types: dict[str, str]) -> BaseTool:
    runner = _mock_runner(data, var_types) if data.kind == "mock" else _external_runner(data, var_types)

    async def run(state: dict, tool_call_id: str, **args: Any) -> Command:
        current = dict(state.get("vars") or {})
        try:
            output, updates, artifact = await runner(args, current)
        except Exception as exc:
            events.emit("warning", where="tool", tool=data.name, error=f"{type(exc).__name__}: {exc}"[:500])
            message = str(exc) if isinstance(exc, ToolFailed) else f"{type(exc).__name__}: {exc}"
            output, updates, artifact = json.dumps({"error": message[:500]}, ensure_ascii=False), {}, {"failed": True}
        message = ToolMessage(content=output, tool_call_id=tool_call_id, name=data.name, artifact=artifact)
        update: dict[str, Any] = {"messages": [message]}
        if updates:
            update["vars"] = updates
        return Command(update=update)

    return StructuredTool.from_function(
        coroutine=run,
        name=data.name,
        description=data.description or data.title or data.name,
        args_schema=_args_model(data.name, data.parameters),
        metadata={"consequential": data.consequential, "kind": data.kind},
    )


# ── knowledge ────────────────────────────────────────────────────────────────

async def search_knowledge(project_id: str, data: KnowledgeData, query: str, current: dict[str, Any]) -> list[dict[str, Any]]:
    from .. import knowledge

    kb = knowledge.get_kb(project_id, data.kb_id)
    ctx = base_context(current, query=query)
    filters = [{"field": f.field, "op": f.op, "value": render(f.value, ctx)} for f in data.filters]
    started = time.perf_counter()
    found = await asyncio.to_thread(knowledge.search, kb, query, filters, data.top_k, data.threshold)
    events.emit("knowledge", kb=kb["name"], query=query, results=len(found), ms=round((time.perf_counter() - started) * 1000))
    return [{"question": r.get("question"), "answer": r.get("answer"), "score": r.get("score"),
             **{k: v for k, v in r.items() if k not in ("question", "answer", "score")}} for r in found]


def knowledge_tool(project_id: str, data: KnowledgeData) -> BaseTool:
    async def run(query: str, state: dict, tool_call_id: str) -> Command:
        try:
            found = await search_knowledge(project_id, data, query, dict(state.get("vars") or {}))
            output = json.dumps({"results": found} if found else {"results": [], "note": "Nothing relevant found."},
                                ensure_ascii=False, default=str)
        except Exception as exc:
            output = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:400]})
        return Command(update={"messages": [ToolMessage(content=output, tool_call_id=tool_call_id, name=data.name)]})

    args = create_model(f"{data.name}_args",
                        query=(str, Field(..., description="What to look up, in the user's words")),
                        state=(Annotated[dict, InjectedState], ...),
                        tool_call_id=(Annotated[str, InjectedToolCallId], ...))
    return StructuredTool.from_function(
        coroutine=run, name=data.name,
        description=data.description or f"Search the knowledge base '{data.title or data.name}' for answers.",
        args_schema=args, metadata={"kind": "knowledge"},
    )
