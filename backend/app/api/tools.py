"""Tool helpers for the editor: MCP tool discovery and trying a Python tool."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..nodes.canvas.tool.data import McpServer
from ..nodes.canvas.tool.runtime import list_mcp_tools, params_from_schema, run_python

router = APIRouter()


@router.post("/api/mcp/tools")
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


@router.post("/api/tools/python/try")
async def try_python(body: PythonTry) -> dict:
    started = time.perf_counter()
    try:
        result = await asyncio.to_thread(run_python, body.code, body.args, body.state, body.timeout)
        return {"ok": True, "result": result, "ms": round((time.perf_counter() - started) * 1000)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:800]}
