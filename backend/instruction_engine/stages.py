"""Model-backed stages outside selection: the fallback progress message."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .llm_client import LLMClient
from .prompts import progress_prompt


class ProgressSchema(BaseModel):
    sentence: str


async def fallback_progress_message(llm: LLMClient, conversation: str, tool_calls: list[dict[str, Any]]) -> str:
    return (await llm.schematic("progress_message", llm.routes.progress, ProgressSchema,
                                progress_prompt(conversation, tool_calls))).sentence.strip()
