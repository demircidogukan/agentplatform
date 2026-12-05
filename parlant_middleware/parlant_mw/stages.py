"""Model-backed stages outside matching: indexing, review, compaction, preamble fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel

from . import events
from .openrouter import OpenRouter
from .prompts import (
    compaction_prompt,
    preamble_prompt,
    relativity_prompt,
    review_prompt,
    signals_prompt,
)
from .types import Rule


class SignalSchema(BaseModel):
    rationale: str
    signals: list[str]
    anti_signals: list[str]


class RelativitySchema(BaseModel):
    rationale: str
    references_other_policies: bool


class ReviewSchema(BaseModel):
    breaches_or_discrepancies: bool
    adjusted_reasoning: str


class SummarySchema(BaseModel):
    summary: str


class PreambleSchema(BaseModel):
    sentence: str


async def index_rules(llm: OpenRouter, rules: Sequence[Rule], signal_count: int = 5, cache_path: str | Path | None = None) -> None:
    """Parlant's startup indexing (route `indexing`): fill signals / anti-signals and
    the cross-reference flag for rules that don't have them. Mutates the rules.

    Results are cached by a hash of the rule text (Parlant caches indexing by content
    too), so restarts don't re-pay for unchanged rules. A failure leaves that rule
    unindexed (it still matches, just with weaker recall) instead of failing startup."""
    cache: dict[str, Any] = {}
    path = Path(cache_path) if cache_path else None
    if path and path.exists():
        cache = json.loads(path.read_text(encoding="utf-8"))

    def key(rule: Rule) -> str:
        return hashlib.sha256(f"{llm.routes.indexing.model}|{signal_count}|{rule.render()}".encode()).hexdigest()[:24]

    async def one(rule: Rule) -> None:
        if (hit := cache.get(key(rule))) is not None:
            if not rule.signals and not rule.anti_signals:
                rule.signals, rule.anti_signals = hit["signals"], hit["anti_signals"]
            if rule.references_other_policies is None:
                rule.references_other_policies = hit["references_other_policies"]
            events.stage("indexing", rule=rule.id, cached=True)
            return
        try:
            await index(rule)
        except Exception as exc:
            events.emit("warning", where="indexing", rule=rule.id, error=repr(exc)[:300])
            return
        cache[key(rule)] = {"signals": list(rule.signals), "anti_signals": list(rule.anti_signals),
                            "references_other_policies": rule.references_other_policies}

    async def index(rule: Rule) -> None:
        jobs = []
        if not rule.signals and not rule.anti_signals:
            jobs.append(llm.schematic("indexing", llm.routes.indexing, SignalSchema, signals_prompt(rule, signal_count)))
        else:
            jobs.append(asyncio.sleep(0, result=None))
        if rule.references_other_policies is None:
            jobs.append(llm.schematic("indexing", llm.routes.indexing, RelativitySchema, relativity_prompt(rule)))
        else:
            jobs.append(asyncio.sleep(0, result=None))
        signals, relativity = await asyncio.gather(*jobs)
        if signals is not None:
            rule.signals = [s.strip() for s in signals.signals if s.strip()][:signal_count]
            rule.anti_signals = [s.strip() for s in signals.anti_signals if s.strip()][:signal_count]
        if relativity is not None:
            rule.references_other_policies = relativity.references_other_policies
        events.stage("indexing", rule=rule.id, signals=rule.signals, anti_signals=rule.anti_signals,
                     references_other_policies=rule.references_other_policies)

    await asyncio.gather(*(one(r) for r in rules if r.matcher is None))
    if path:
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


async def review(llm: OpenRouter, kind: str, conversation: str, rules: Sequence[Rule], subject: str, tools: str = "") -> ReviewSchema:
    """`review.tools` / `review.message`."""
    events.status("processing", "Reviewing tool use" if kind == "tools" else "Reviewing message")
    result = await llm.schematic(f"review.{'tools' if kind == 'tools' else 'message'}", llm.routes.review, ReviewSchema,
                                 review_prompt(kind, conversation, rules, subject, tools))
    events.emit("review", kind=kind, passed=not result.breaches_or_discrepancies,
                notes=result.adjusted_reasoning or None)
    return result


async def compact(llm: OpenRouter, previous: str | None, conversation: str) -> str:
    events.status("processing", "Compacting session")
    return (await llm.schematic("compaction", llm.routes.compaction, SummarySchema,
                                compaction_prompt(previous, conversation))).summary


async def fallback_preamble(llm: OpenRouter, conversation: str, tool_calls: list[dict[str, Any]]) -> str:
    return (await llm.schematic("preamble", llm.routes.preamble, PreambleSchema,
                                preamble_prompt(conversation, tool_calls))).sentence.strip()
