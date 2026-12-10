"""Conversation turns with a request log.

Every turn from the public API, the studio's test chat and scenario tests goes through
ConversationService: it passes the runner's events on and records the turn in
data/requests.db (what was asked, the reply, instructions used, tool calls, variable
changes, box timings and the engine trace).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, AsyncIterator, Iterator

from . import storage
from .runtime.runner import Runtime
from .schema import Project

DB = storage.REQUESTS_DB
_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY, project_id TEXT, ts REAL, source TEXT, label TEXT, trace_id TEXT,
  conversation_id TEXT, message TEXT, reply TEXT, status TEXT, http_status INTEGER,
  error TEXT, duration_ms INTEGER, detail TEXT);
CREATE INDEX IF NOT EXISTS req_project ON requests(project_id, ts);
CREATE INDEX IF NOT EXISTS req_conv ON requests(conversation_id);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, project_id TEXT, created REAL, source TEXT, label TEXT, initial_state TEXT);
"""
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    """The process's one connection to the request log (opened and set up once), inside a
    transaction. Serialized by _lock: the API calls this from worker threads and the event loop."""
    global _conn
    with _lock:
        if _conn is None:
            DB.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(DB, check_same_thread=False)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(_SCHEMA)
            _conn = con
        with _conn:
            yield _conn


def _titles(project: Project) -> dict[str, tuple[str, str]]:
    """instruction / box id → (title, agent box id)."""
    out: dict[str, tuple[str, str]] = {}
    for n in project.flow.nodes:
        if n.type != "agent":
            continue
        for b in (n.data.get("canvas") or {}).get("nodes", []):
            d = b.get("data") or {}
            out[b["id"]] = (d.get("title") or d.get("name") or d.get("when") or b["id"], n.id)
    return out


_TIMELINE_MAX = 1000


class ConversationService:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime

    async def turn(self, project: Project, *, conversation_id: str | None, message: str | None,
                   state: dict[str, Any] | None = None, trace_id: str | None = None,
                   source: str = "api", label: str = "",
                   interrupted: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
        rid = "req_" + uuid.uuid4().hex[:12]
        started = time.time()
        titles = _titles(project)
        rules: dict[str, dict[str, Any]] = {}
        steps: dict[str, dict[str, Any]] = {}
        trace: list[dict[str, Any]] = []
        knowledge: list[dict[str, Any]] = []
        # Every event with its time (ms after the turn began), so the trace can be rebuilt as the test chat
        # draws it. Streamed tokens fold into one entry per reply; "sent" (the prompts) only exists for
        # test-chat turns.
        timeline: list[dict[str, Any]] = []
        streams: dict[str, dict[str, Any]] = {}
        cid, tid, done, error = conversation_id, trace_id, None, None
        try:
            async for event in self.runtime.turn(project, conversation_id=conversation_id, message=message,
                                                 state=state, trace_id=trace_id, record_sent=source == "chat",
                                                 interrupted=interrupted):
                kind = event["type"]
                at = round((time.time() - started) * 1000)
                if kind == "token":
                    if event.get("id") in streams:
                        streams[event["id"]]["text"] += event.get("text") or ""
                    elif len(timeline) < _TIMELINE_MAX:
                        streams[event.get("id")] = {**event, "at": at}
                        timeline.append(streams[event.get("id")])
                elif kind not in ("start", "done") and len(timeline) < _TIMELINE_MAX:
                    timeline.append({**event, "at": at})
                if kind == "start":
                    cid, tid = event["conversation_id"], event["trace_id"]
                    event = {**event, "request_id": rid}
                    if conversation_id is None:
                        self._new_conversation(project.id, cid, source, label, state)
                elif kind == "node":
                    s = steps.setdefault(event["node"], {"node": event["node"], "order": len(steps)})
                    s.update(status=event["status"], ms=event.get("ms", s.get("ms")), error=event.get("error"))
                elif kind == "trace":
                    if event.get("event") == "stage" and event.get("stage") == "selection.resolved":
                        for sel in event.get("selected") or []:
                            iid = sel.get("instruction")
                            title, agent = titles.get(iid, (iid, event.get("node")))
                            rules[iid] = {"node_id": iid, "agent": agent, "title": title, "why": sel.get("why") or sel.get("by") or ""}
                    elif event.get("event") == "knowledge":
                        knowledge.append({k: event.get(k) for k in ("kb", "query", "results", "ms")})
                    if event.get("event") not in ("status", "sent") and len(trace) < 300:  # prompts are not logged
                        trace.append({k: v for k, v in event.items() if k != "type"})
                elif kind == "done":
                    done = event
                elif kind == "error":
                    error = event
                yield event
        finally:  # also when the caller stops reading right after "done"
            self._finish(rid, project, started, source, label, tid, cid, message, state, conversation_id,
                         steps, rules, knowledge, trace, done, error, interrupted, timeline)

    def _finish(self, rid, project, started, source, label, tid, cid, message, state, conversation_id,
                steps, rules, knowledge, trace, done, error, interrupted=None, timeline=None) -> None:
        ms = round((time.time() - started) * 1000)
        detail: dict[str, Any] = {
            "request": {"conversation_id": conversation_id, "message": message, "state": state,
                        **({"interrupted": interrupted} if interrupted else {})},
            "steps": sorted(steps.values(), key=lambda s: s["order"]),
            "rules": list(rules.values()),
            "knowledge": knowledge,
            "events": trace,
            "timeline": timeline or [],
        }
        if done:
            detail.update(
                messages=[m["text"] for m in done["messages"] if m["role"] == "assistant"],
                tool_calls=[{"tool": t.get("name"), "node": t.get("node"), "arguments": t.get("args"),
                             "result": t.get("result"), "ms": t.get("ms")} for t in done["tool_calls"]],
                state_changes=[{"key": k, "from": v["from"], "to": v["to"]} for k, v in done["var_changes"].items()],
                state=done["vars"], waiting=done.get("waiting"),
            )
        elif not error:
            error = {"message": "The request was cancelled before the turn finished"}
        self._log(rid, project.id, started, source, label, tid or "", cid, message,
                  detail.get("messages") or [], "ok" if done else "error",
                  200 if done else (422 if error and error.get("issues") else 400),
                  (error or {}).get("message"), done.get("ms", ms) if done else ms, detail)

    async def run(self, project: Project, **kwargs: Any) -> dict[str, Any]:
        """A whole turn as one result (non-streaming API, tests)."""
        out: dict[str, Any] = {}
        async for event in self.turn(project, **kwargs):
            if event["type"] == "start":
                out["request_id"] = event["request_id"]
            elif event["type"] == "done":
                out.update({k: v for k, v in event.items() if k != "type"})
            elif event["type"] == "error":
                out["error"] = event
        return out

    # ── storage ─────────────────────────────────────────────────────────────
    @staticmethod
    def _new_conversation(project_id: str, cid: str, source: str, label: str, state: dict | None) -> None:
        with _db() as con:
            con.execute("INSERT OR IGNORE INTO conversations VALUES (?,?,?,?,?,?)",
                        (cid, project_id, time.time(), source, label, json.dumps(state or {}, ensure_ascii=False, default=str)))

    @staticmethod
    def _log(rid, project_id, ts, source, label, trace_id, cid, message, reply, status, http_status, error, ms, detail) -> None:
        with _db() as con:
            con.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (rid, project_id, ts, source, label, trace_id, cid, message,
                         json.dumps(reply, ensure_ascii=False), status, http_status, error, ms,
                         json.dumps(detail, ensure_ascii=False, default=str)))


def list_requests(project_id: str, *, trace_id: str = "", conversation_id: str = "", q: str = "", source: str = "",
                  status: str = "", date_from: str = "", date_to: str = "", limit: int = 100, offset: int = 0) -> dict:
    where, args = ["project_id = ?"], [project_id]
    if trace_id:
        where.append("trace_id LIKE ?"); args.append(f"%{trace_id}%")
    if conversation_id:
        where.append("conversation_id LIKE ?"); args.append(f"%{conversation_id}%")
    if q:
        where.append("(message LIKE ? OR reply LIKE ? OR error LIKE ?)"); args += [f"%{q}%"] * 3
    if source:
        where.append("source = ?"); args.append(source)
    if status:
        where.append("status = ?"); args.append(status)
    for value, op in ((date_from, ">="), (date_to, "<=")):
        if value:
            try:
                from datetime import datetime

                where.append(f"ts {op} ?"); args.append(datetime.fromisoformat(value).timestamp())
            except ValueError:
                pass
    sql = " AND ".join(where)
    with _db() as con:
        total = con.execute(f"SELECT COUNT(*) FROM requests WHERE {sql}", args).fetchone()[0]
        rows = con.execute(f"SELECT id, ts, source, label, trace_id, conversation_id, message, reply, status, http_status, "
                           f"error, duration_ms FROM requests WHERE {sql} ORDER BY ts DESC LIMIT ? OFFSET ?",
                           [*args, limit, offset]).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        reply = json.loads(d["reply"] or "[]")
        d["reply"] = "\n".join(reply) if isinstance(reply, list) else reply
        items.append(d)
    return {"total": total, "items": items}


def conversation_log(project_id: str, cid: str) -> dict | None:
    with _db() as con:
        conv = con.execute("SELECT * FROM conversations WHERE id = ? AND project_id = ?", (cid, project_id)).fetchone()
        rows = con.execute("SELECT * FROM requests WHERE conversation_id = ? AND project_id = ? ORDER BY ts",
                           (cid, project_id)).fetchall()
    if not conv and not rows:
        return None
    turns = []
    for r in rows:
        d = dict(r)
        d["detail"] = json.loads(d["detail"] or "{}")
        d["reply"] = json.loads(d["reply"] or "[]")
        turns.append(d)
    c = dict(conv) if conv else {"id": cid, "source": rows[0]["source"], "label": "", "created": rows[0]["ts"], "initial_state": "{}"}
    c["initial_state"] = json.loads(c.get("initial_state") or "{}")
    return {"conversation": c, "turns": turns}


def delete_project_log(project_id: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM requests WHERE project_id = ?", (project_id,))
        con.execute("DELETE FROM conversations WHERE project_id = ?", (project_id,))
