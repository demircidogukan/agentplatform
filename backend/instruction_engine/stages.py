"""Model-backed stages outside selection: enrichment, checks, history summary,
fallback progress message."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel

from . import events
from .llm_client import LLMClient
from .prompts import check_prompt, cross_reference_prompt, examples_prompt, progress_prompt, summary_prompt
from .definitions import Instruction


# Several agents can share one enrichment cache file: writes merge under this lock.
_CACHE_LOCK = threading.Lock()


def _read_cache(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        return {}


def _merge_cache(path: Path, entries: dict[str, Any]) -> None:
    """Add entries to the cache file without dropping other agents' entries (atomic write)."""
    with _CACHE_LOCK:
        merged = {**_read_cache(path), **entries}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)


class ExamplesSchema(BaseModel):
    rationale: str
    trigger_examples: list[str]
    non_trigger_examples: list[str]


class CrossReferenceSchema(BaseModel):
    rationale: str
    refers_to_other_instructions: bool


class CheckSchema(BaseModel):
    has_violation: bool
    correction: str


class SummarySchema(BaseModel):
    summary: str


class ProgressSchema(BaseModel):
    sentence: str


async def enrich_instructions(
    llm: LLMClient,
    instructions: Sequence[Instruction],
    example_count: int = 5,
    cache_path: str | Path | None = None,
) -> None:
    """Startup (route `enrichment`): write trigger / non-trigger examples and the
    cross-reference flag for instructions that lack them. Mutates the instructions.

    Cached by a hash of the instruction text, so restarts don't pay again for
    unchanged instructions. A failure leaves that instruction without examples (it
    still works, with a weaker semantic prefilter) instead of failing startup."""
    path = Path(cache_path) if cache_path else None
    cache: dict[str, Any] = _read_cache(path) if path else {}

    def key(ins: Instruction) -> str:
        return hashlib.sha256(f"{llm.routes.enrichment.model}|{example_count}|{ins.render()}".encode()).hexdigest()[:24]

    async def one(ins: Instruction) -> None:
        if (hit := cache.get(key(ins))) is not None:
            if not ins.trigger_examples and not ins.non_trigger_examples:
                ins.trigger_examples, ins.non_trigger_examples = hit["trigger_examples"], hit["non_trigger_examples"]
            if ins.refers_to_other_instructions is None:
                ins.refers_to_other_instructions = hit["refers_to_other_instructions"]
            events.stage("enrich", instruction=ins.id, cached=True)
            return
        try:
            await enrich(ins)
        except Exception as exc:
            events.emit("warning", where="enrich", instruction=ins.id, error=repr(exc)[:300])
            return
        cache[key(ins)] = {"trigger_examples": list(ins.trigger_examples),
                           "non_trigger_examples": list(ins.non_trigger_examples),
                           "refers_to_other_instructions": ins.refers_to_other_instructions}

    async def enrich(ins: Instruction) -> None:
        jobs: list[Any] = []
        if not ins.trigger_examples and not ins.non_trigger_examples:
            jobs.append(llm.schematic("enrich", llm.routes.enrichment, ExamplesSchema, examples_prompt(ins, example_count)))
        else:
            jobs.append(asyncio.sleep(0, result=None))
        if ins.refers_to_other_instructions is None:
            jobs.append(llm.schematic("enrich", llm.routes.enrichment, CrossReferenceSchema, cross_reference_prompt(ins)))
        else:
            jobs.append(asyncio.sleep(0, result=None))
        examples, cross = await asyncio.gather(*jobs)
        if examples is not None:
            ins.trigger_examples = [s.strip() for s in examples.trigger_examples if s.strip()][:example_count]
            ins.non_trigger_examples = [s.strip() for s in examples.non_trigger_examples if s.strip()][:example_count]
        if cross is not None:
            ins.refers_to_other_instructions = cross.refers_to_other_instructions
        events.stage("enrich", instruction=ins.id, trigger_examples=ins.trigger_examples,
                     non_trigger_examples=ins.non_trigger_examples,
                     refers_to_other_instructions=ins.refers_to_other_instructions)

    await asyncio.gather(*(one(i) for i in instructions if not i.exact))
    if path:
        _merge_cache(path, cache)


async def check(llm: LLMClient, kind: str, conversation: str, instructions: Sequence[Instruction],
                subject: str, tools: str = "") -> CheckSchema:
    """kind "tools": the tool calls about to run; "reply": the draft reply about to be sent."""
    events.status("processing", "Checking tool calls" if kind == "tools" else "Checking reply")
    result = await llm.schematic(f"check.{'tool_calls' if kind == 'tools' else 'reply'}", llm.routes.checker, CheckSchema,
                                 check_prompt(kind, conversation, instructions, subject, tools))
    events.emit("check", kind=kind, passed=not result.has_violation, notes=result.correction or None)
    return result


async def summarize_history(llm: LLMClient, previous: str | None, conversation: str) -> str:
    events.status("processing", "Summarizing history")
    return (await llm.schematic("summarize", llm.routes.summarizer, SummarySchema,
                                summary_prompt(previous, conversation))).summary


async def fallback_progress_message(llm: LLMClient, conversation: str, tool_calls: list[dict[str, Any]]) -> str:
    return (await llm.schematic("progress_message", llm.routes.progress, ProgressSchema,
                                progress_prompt(conversation, tool_calls))).sentence.strip()
