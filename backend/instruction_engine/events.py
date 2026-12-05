"""Pipeline events, written to LangGraph's custom stream.

Every event goes to two places, so either consumer API sees it:

  graph.astream(..., stream_mode=["custom", ...])
      -> chunk is a dict with `"event": <kind>`
  graph.astream_events(..., version="v2")
      -> {"event": "on_custom_event", "name": "engine.<kind>", "data": {...}}

Kinds:

  status            {status, message?}       acknowledged / processing / ready
  model_call        {route, model, ms, ...}  every LLM / embedding / batch request
  stage             {stage, ...}             what each pipeline stage decided
  progress_message  {text}                   shown BEFORE tools run
  tool_call         {name, args, id}         right before a tool executes
  tool_result       {name, id, content}
  check             {kind, passed, notes}    tool-call / reply check verdicts
  message           {text}                   the final reply of a step
  warning           {where, error}           a stage failed open
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger("instruction_engine")


def _writer() -> Callable[[Any], None] | None:
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # outside a graph run
        return None


def emit(_kind: str, /, **data: Any) -> None:
    payload = {"event": _kind, **data}
    logger.debug("%s %s", _kind, data)
    writer = _writer()
    if writer is not None:
        try:
            writer(payload)
        except Exception:
            pass
    try:
        from langchain_core.callbacks.manager import dispatch_custom_event

        dispatch_custom_event(f"engine.{_kind}", payload)
    except Exception:  # outside a runnable run
        pass


def status(status: str, message: str | None = None, **data: Any) -> None:
    emit("status", status=status, message=message, **data)


def stage(name: str, **data: Any) -> None:
    emit("stage", stage=name, **data)
