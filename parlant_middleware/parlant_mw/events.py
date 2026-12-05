"""Pipeline events, written to LangGraph's custom stream.

Every event goes to two places, so either consumer API sees it:

  agent.astream(..., stream_mode=["custom", ...])
      -> chunk is a dict with `"parlant": <kind>`
  agent.astream_events(..., version="v2")
      -> {"event": "on_custom_event", "name": "parlant.<kind>", "data": {...}}

Kinds:

  status        {status, message?}         acknowledged / processing / ready / error
  model_call    {route, model, ms, ...}    every LLM / embedding / decision request
  stage         {stage, ...}               what each pipeline stage decided
  preamble      {text}                     shown BEFORE tools run
  tool_call     {name, args, id}           right before a tool executes
  tool_result   {name, id, content}
  review        {kind, passed, notes}
  message       {text}                     the final reply of a step
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger("parlant_mw")


def _writer() -> Callable[[Any], None] | None:
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # outside a graph run
        return None


def emit(_kind: str, /, **data: Any) -> None:
    payload = {"parlant": _kind, **data}
    logger.debug("%s %s", _kind, data)
    writer = _writer()
    if writer is not None:
        try:
            writer(payload)
        except Exception:
            pass
    try:
        from langchain_core.callbacks.manager import dispatch_custom_event

        dispatch_custom_event(f"parlant.{_kind}", payload)
    except Exception:  # outside a runnable run
        pass


def status(status: str, message: str | None = None, **data: Any) -> None:
    emit("status", status=status, message=message, **data)


def stage(name: str, **data: Any) -> None:
    emit("stage", stage=name, **data)
