"""History summary for the Agent box.

LangChain's SummarizationMiddleware does the mechanics: when to summarize, where to cut without
splitting a tool call from its result, and replacing the older messages. What is ours: the
prompt (a live conversation, not a coding session), the wording of the summary message, and
the trace event.

The summary is a message in the conversation itself, first, a user message marked
`lc_source: "summarization"` (`is_summary()`), so every box that reads the history sees it.
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import HumanMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from instruction_engine import events, is_summary, text_of

# Summarize once the history passes this many (estimated) tokens; keep the newest messages as they are.
TRIGGER = ("tokens", 32_000)
KEEP = ("messages", 20)

SUMMARY_PROMPT = """\
You are summarizing the earlier part of a live conversation between a user and an assistant that \
works for a business (support, sales, collections...). Your summary replaces those messages: the \
assistant will continue the conversation reading only your summary and the most recent messages.

Keep, with names, numbers, dates, amounts and ids exactly as written:
- who the user is and every fact they gave;
- what was checked or verified and the result, including tool results that still matter;
- what the user asked for, and whether it was done, refused or is still open;
- everything the assistant promised, offered or said it would do;
- objections or the user's mood when they matter for how to go on, and the language the user speaks.

Leave out greetings, small talk, repetitions and the assistant's wording. Never add anything that \
is not in the messages. If an earlier summary is among them, fold it in. Write short plain \
sentences or bullet points, no headings, at most 250 words. Answer with the summary only.

<messages>
{messages}
</messages>"""


def summary_message(text: str) -> HumanMessage:
    return HumanMessage(content=f"Summary of the conversation so far (it replaces the older messages):\n\n{text}",
                        additional_kwargs={"lc_source": "summarization"})


class HistorySummary(SummarizationMiddleware):
    def __init__(self, model: Any, **kwargs: Any) -> None:
        kwargs.setdefault("trigger", TRIGGER)
        kwargs.setdefault("keep", KEEP)
        kwargs.setdefault("summary_prompt", SUMMARY_PROMPT)
        # LangChain trims what it summarizes to the last 4000 tokens by default: the start of a
        # long conversation, and the previous summary with it, would be lost.
        kwargs.setdefault("trim_tokens_to_summarize", None)
        super().__init__(model, **kwargs)

    @staticmethod
    def _build_new_messages(summary: str) -> list[HumanMessage]:
        return [summary_message(summary)]

    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        update = await super().abefore_model(state, runtime)
        if update:
            new = update.get("messages") or []
            summary = next((m for m in new if is_summary(m)), None)
            kept = sum(1 for m in new if not is_summary(m) and getattr(m, "id", None) != REMOVE_ALL_MESSAGES)
            events.stage("summary.done", removed_messages=len(state["messages"]) - kept,
                         summary=text_of(summary) if summary is not None else "")
        return update
