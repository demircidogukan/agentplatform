"""Runs conversation turns against a project's compiled graph and turns LangGraph's
stream into the platform's event stream.

Events (type → data):
  start      {conversation_id, trace_id}
  node       {node, status: "start"|"end"|"error", ms?, error?}   a flow box ran
  token      {node, id, text}                    reply text as it is written
  message    {node, kind: "reply"|"progress", text}   a whole message for the user
  tool       {node, phase: "call"|"result", name, id, args?, content?, vars?}
  trace      {node, event, ...}                  engine internals: selection, model calls, checks, routes
  done       {conversation_id, trace_id, messages, tool_calls, vars, var_changes, ms, waiting}
             waiting: the "Ask the user" box that waits for the next message, or null
  error      {message, issues?}
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, RemoveMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from instruction_engine import is_summary, text_of

from .. import storage
from ..compiler.build import ROW, WAIT, CompileError, compile_project
from ..nodes.flow.state.node import StateData
from ..schema import OUTPUTS, USER_MESSAGE, Project
from ..templating import coerce
from .models import ModelError, Models


@dataclass
class _Compiled:
    key: tuple
    graph: Any


def _waiting(snap: Any) -> str | None:
    """The "Ask the user" box this conversation is paused at, if any."""
    for task in getattr(snap, "tasks", ()) or ():
        if getattr(task, "interrupts", None) and task.name.endswith(WAIT):
            return task.name[: -len(WAIT)]
    return None


def _message_out(m: Any) -> dict[str, Any] | None:
    if is_summary(m):  # the history summary is for the models, not part of the chat
        return None
    if isinstance(m, HumanMessage):
        return {"id": m.id, "role": "user", "text": text_of(m)}
    if isinstance(m, AIMessage) and m.additional_kwargs.get("interrupted"):
        return {"id": m.id, "role": "assistant", "text": m.additional_kwargs.get("heard", ""), "kind": "reply",
                "node": m.name, "interrupted": True}
    if isinstance(m, AIMessage) and text_of(m).strip():
        return {"id": m.id, "role": "assistant", "text": text_of(m),
                "kind": "progress" if m.tool_calls else "reply", "node": m.name}
    return None


INTERRUPTED_NOTE = "[The user spoke over this reply: they heard only the words above, not the rest.]"


def _interruption(messages: list[Any], interrupted: dict[str, Any]) -> list[Any]:
    """The edits that make the history say what the user really heard of the last reply before they spoke over it.

    The last reply (an assistant message without tool calls, after the last user message; from `node` when given)
    is cut to `heard` and marked; later replies of that turn, never heard, are dropped. When the reply was never
    saved (its turn was cancelled), the heard words are added as a reply of their own. Nothing heard: nothing kept.
    """
    heard = " ".join(str(interrupted.get("heard") or "").split())
    node = interrupted.get("node") or None
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    replies = [m for m in messages[last_user + 1:]
               if isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip() and not is_summary(m)]
    target = next((m for m in reversed(replies) if node is None or m.name == node), None)
    later = replies[replies.index(target) + 1:] if target is not None else []
    edits: list[Any] = [RemoveMessage(id=m.id) for m in later]
    marked = {"interrupted": True, "heard": heard}
    if target is not None and heard:
        edits.insert(0, AIMessage(id=target.id, name=target.name, content=f"{heard} … {INTERRUPTED_NOTE}",
                                  additional_kwargs={**target.additional_kwargs, **marked}))
    elif target is not None:
        edits.insert(0, RemoveMessage(id=target.id))
    elif heard:
        edits.append(AIMessage(id=uuid.uuid4().hex, name=node, content=f"{heard} … {INTERRUPTED_NOTE}",
                               additional_kwargs=marked))
    return edits


def _starting_values(project: Project) -> dict[str, Any]:
    entry = next((n for n in project.flow.nodes if n.type == "state"), None)
    if entry is None:
        return {}
    try:
        variables = StateData.model_validate(entry.data).variables
    except Exception:
        return {}
    return {v.name: coerce(v.default, v.type) for v in variables if v.name}


class Runtime:
    def __init__(self, checkpointer: BaseCheckpointSaver | None) -> None:
        self.checkpointer = checkpointer
        self._compiled: dict[str, _Compiled] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def graph_for(self, project: Project) -> Any:
        key = (project.updated_at, storage.models_version(), storage.kbs_version(project.id))
        cached = self._compiled.get(project.id)
        if cached and cached.key == key:
            return cached.graph
        graph = compile_project(project, Models(), storage.runtime_dir(project.id), self.checkpointer)
        self._compiled[project.id] = _Compiled(key, graph)
        return graph

    def forget(self, project_id: str | None = None) -> None:
        if project_id is None:
            self._compiled.clear()
        else:
            self._compiled.pop(project_id, None)

    async def delete_project(self, project_id: str) -> int:
        """Forget the compiled flow and delete the project's conversations from the
        checkpointer. Returns how many conversations were deleted."""
        self.forget(project_id)
        if self.checkpointer is None:
            return 0
        prefix = f"{project_id}:"
        threads = {
            tid async for c in self.checkpointer.alist(None)
            if str(tid := c.config["configurable"].get("thread_id", "")).startswith(prefix)
        }
        for tid in threads:
            await self.checkpointer.adelete_thread(tid)
        return len(threads)

    @staticmethod
    def config(project_id: str, conversation_id: str, trace_id: str | None = None) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": f"{project_id}:{conversation_id}"},
            "recursion_limit": 100,
            "metadata": {"trace_id": trace_id} if trace_id else {},
        }

    async def history(self, project: Project, conversation_id: str) -> dict[str, Any] | None:
        graph = self.graph_for(project)
        snap = await graph.aget_state(self.config(project.id, conversation_id))
        if not snap.values:
            return None
        return {
            "conversation_id": conversation_id,
            "messages": [o for m in snap.values.get("messages", []) if (o := _message_out(m))],
            "vars": snap.values.get("vars", {}),
            "waiting": _waiting(snap),
        }

    async def turn(
        self,
        project: Project,
        *,
        conversation_id: str | None,
        message: str | None,
        state: dict[str, Any] | None = None,
        trace_id: str | None = None,
        record_sent: bool = False,  # report each agent's model request ("sent" trace events)
        interrupted: dict[str, Any] | None = None,  # {node, heard}: the user spoke over the last reply
    ) -> AsyncIterator[dict[str, Any]]:
        started = time.perf_counter()
        trace_id = trace_id or uuid.uuid4().hex
        try:
            graph = self.graph_for(project)
        except CompileError as exc:
            yield {"type": "error", "message": "The flow has errors", "issues": [i.model_dump() for i in exc.issues]}
            return
        except ModelError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        except Exception as exc:  # a box that can't be built (bad settings the validator missed)
            yield {"type": "error", "message": f"Could not build the flow: {type(exc).__name__}: {exc}"[:1000]}
            return

        if not project.interactive and conversation_id is not None:
            yield {"type": "error", "message": "This project is not interactive: every request is a new run, "
                                               "send it without conversation_id"}
            return

        new = conversation_id is None
        conversation_id = conversation_id or uuid.uuid4().hex
        config = self.config(project.id, conversation_id, trace_id)
        config["configurable"]["record_sent"] = record_sent
        thread_id = config["configurable"]["thread_id"]
        lock = self._locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            yield {"type": "error", "message": "This conversation is still answering the previous message"}
            return

        try:
            # aclosing: when the caller stops reading early, the lock is released right away.
            async with aclosing(self._locked_turn(lock, graph, config, project, new, conversation_id, trace_id,
                                                  message, state, started, interrupted)) as events:
                async for event in events:
                    yield event
        finally:
            if not lock.locked():  # nobody waits on these locks: drop it so the map doesn't grow
                self._locks.pop(thread_id, None)

    async def _locked_turn(self, lock: asyncio.Lock, graph: Any, config: dict[str, Any], project: Project, new: bool,
                           conversation_id: str, trace_id: str, message: str | None, state: dict[str, Any] | None,
                           started: float, interrupted: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
        async with lock:
            snap = await graph.aget_state(config)
            if not new and not snap.values:
                yield {"type": "error", "message": f"Unknown conversation '{conversation_id}'"}
                return
            if not message and not new:
                yield {"type": "error", "message": "A message is required to continue a conversation"}
                return
            before_ids = {m.id for m in (snap.values.get("messages") or [])}
            before_vars = dict(snap.values.get("vars") or {})
            if new:  # a new conversation starts from the State box's values, not from nothing
                before_vars = {**_starting_values(project), **(state or {})}

            edits = _interruption(snap.values.get("messages") or [], interrupted) if interrupted and not new else []
            inp: Any = {}
            if not new and _waiting(snap):  # an "Ask the user" box gets this message as its answer
                inp = Command(resume=message, update={"messages": edits}) if edits else Command(resume=message)
            else:
                if message or edits:
                    inp["messages"] = edits + ([HumanMessage(content=message)] if message else [])
                if new and state:
                    inp["vars"] = dict(state)

            yield {"type": "start", "conversation_id": conversation_id, "trace_id": trace_id}
            tool_calls: dict[str, dict[str, Any]] = {}
            node_started: dict[str, float] = {}
            try:
                async for ns, mode, chunk in graph.astream(
                    inp, config, stream_mode=["custom", "messages", "tasks"], subgraphs=True
                ):
                    for event in self._translate(ns, mode, chunk, node_started, tool_calls):
                        yield event
            except Exception as exc:  # the turn failed; the checkpoint keeps what finished
                yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"[:2000]}
                return

            snap = await graph.aget_state(config)
            values = snap.values or {}
            after_vars = dict(values.get("vars") or {})
            yield {
                "type": "done",
                "conversation_id": conversation_id,
                "trace_id": trace_id,
                "messages": [o for m in values.get("messages", [])
                             if m.id not in before_ids and not m.additional_kwargs.get("interrupted") and (o := _message_out(m))],
                "tool_calls": list(tool_calls.values()),
                "vars": after_vars,
                "var_changes": {k: {"from": before_vars.get(k), "to": v}
                                for k, v in after_vars.items()
                                if k not in (OUTPUTS, USER_MESSAGE) and before_vars.get(k, object()) != v},
                "ms": round((time.perf_counter() - started) * 1000),
                "waiting": _waiting(snap),
            }

    @staticmethod
    def _translate(ns: tuple, mode: str, chunk: Any, node_started: dict[str, float],
                   tool_calls: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        top = ns[0].split(":")[0] if ns else None
        if mode == "tasks":
            if ns:  # only the flow's own boxes
                return []
            name = chunk.get("name")
            if not name or name.startswith("__"):
                return []
            if name.endswith(WAIT):
                name = name[: -len(WAIT)]
            name = name.split(ROW)[0]  # one reply of a Replies box
            if "input" in chunk:
                node_started[chunk["id"]] = time.perf_counter()
                return [{"type": "node", "node": name, "status": "start"}]
            t0 = node_started.pop(chunk.get("id"), None)
            ms = round((time.perf_counter() - t0) * 1000) if t0 else None
            if chunk.get("interrupts"):
                return [{"type": "node", "node": name, "status": "waiting", "ms": ms}]
            if chunk.get("error"):
                return [{"type": "node", "node": name, "status": "error", "ms": ms, "error": str(chunk["error"])[:500]}]
            return [{"type": "node", "node": name, "status": "end", "ms": ms}]

        if mode == "messages":
            msg, meta = chunk
            tags = meta.get("tags") or []
            if "chat" not in tags or not isinstance(msg, AIMessageChunk):
                return []
            text = text_of(msg)
            if not text:
                return []
            node = next((t[5:] for t in tags if t.startswith("node:")), top)
            return [{"type": "token", "node": node, "id": msg.id, "text": text}]

        if mode == "custom" and isinstance(chunk, dict) and "event" in chunk:
            data = {k: v for k, v in chunk.items() if k != "event"}
            kind = chunk["event"]
            node = data.pop("node", None) or top
            if kind in ("message", "progress_message"):
                return [{"type": "message", "node": node, "kind": "reply" if kind == "message" else "progress",
                         "text": data.get("text", "")}]
            if kind == "tool_call":
                call = {"node": node, "name": data["name"], "id": data.get("id"), "args": data.get("args")}
                tool_calls[data.get("id") or f"{len(tool_calls)}"] = call
                return [{"type": "tool", "phase": "call", **call}]
            if kind == "tool_result":
                entry = tool_calls.setdefault(data.get("id") or f"{len(tool_calls)}", {"node": node, "name": data["name"]})
                entry.update(result=data.get("content"), ms=data.get("ms"), vars=data.get("vars"))
                return [{"type": "tool", "phase": "result", "node": node, "name": data["name"], "id": data.get("id"),
                         "content": data.get("content"), "vars": data.get("vars"), "ms": data.get("ms")}]
            return [{"type": "trace", "node": node, "event": kind, **data}]
        return []
