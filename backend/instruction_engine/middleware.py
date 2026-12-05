"""InstructionMiddleware: per-turn instruction selection and checks around a LangChain agent.

    abefore_agent    acknowledged → Thinking → select instructions (predicate / semantic /
                     LLM check + links) + glossary
    abefore_model    after a tool step: re-check tool-gated instructions, fold in
                     tool-returned instructions
    awrap_model_call system + step prompt, tool catalog, progress message BEFORE tools,
                     tool-call check / reply check with regeneration, give-up
    awrap_tool_call  tool_call / tool_result events, tool-returned instructions
    aafter_agent     ready, history summary, active-set pruning
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
import uuid
from typing import Annotated, Any, Awaitable, Callable, Sequence

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.types import Command
from typing_extensions import NotRequired

from . import events
from .config import ModelRoutes, ReasoningLevel, Settings
from .definitions import ContextValue, GlossaryTerm, Instruction, Link
from .llm_client import LLMClient
from .prefilter import GlossarySelector, SemanticPrefilter
from .prompts import PROGRESS_NOTES, render_conversation, step_instructions, system_instructions, text_of
from .selection import InstructionSelector, TurnContext
from .stages import check, enrich_instructions, fallback_progress_message, summarize_history
from .tool_gate import refuse

_SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


def _tool_progress(tool: Any) -> tuple[str, str]:
    """A tool's (progress mode, own text); tools that say nothing are "ai"."""
    meta = getattr(tool, "metadata", None) or {}
    return meta.get("progress") or "ai", str(meta.get("progress_text") or "").strip()


class InstructionState(AgentState):
    # Engine memory across turns: active set, glossary terms, summary, ...
    instruction_session: NotRequired[dict[str, Any]]
    instruction_turn_id: NotRequired[str]
    # Free-form conversation variables; tools may update them (merged, not replaced).
    vars: NotRequired[Annotated[dict[str, Any], merge_dicts]]


def _tool_name(tool: Any) -> str | None:
    if hasattr(tool, "name"):
        return tool.name
    if isinstance(tool, dict):
        return tool.get("name") or (tool.get("function") or {}).get("name")
    return None


def _tool_message(result: Any) -> ToolMessage | None:
    if isinstance(result, ToolMessage):
        return result
    if isinstance(result, Command) and isinstance(result.update, dict):
        return next((m for m in result.update.get("messages", []) if isinstance(m, ToolMessage)), None)
    return None


class InstructionMiddleware(AgentMiddleware[InstructionState]):
    state_schema = InstructionState

    def __init__(
        self,
        *,
        instructions: Sequence[Instruction],
        links: Sequence[Link] = (),
        terms: Sequence[GlossaryTerm] = (),
        context_values: Sequence[ContextValue] = (),
        agent_name: str = "the assistant",
        agent_description: str | Callable[[TurnContext], str] = "",
        routes: ModelRoutes | None = None,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        api_key: str | None = None,
        enrichment_cache_path: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__()
        if name:
            self.name = name  # distinct names let several agents live in one graph
        self.routes = llm.routes if llm is not None else (routes or ModelRoutes())
        self.settings = settings or Settings()
        self.llm = llm or LLMClient(self.routes, api_key=api_key)
        self.instructions = list(instructions)
        self.terms = list(terms)
        self.context_values = list(context_values)
        self.agent_name = agent_name
        self.agent_description = agent_description
        self.enrichment_cache_path = enrichment_cache_path
        self.prefilter = SemanticPrefilter(self.llm, self.settings)
        self.glossary = GlossarySelector(self.llm, self.settings, self.terms)
        static_description = agent_description if isinstance(agent_description, str) else ""
        self.selector = InstructionSelector(self.llm, self.settings, self.instructions, links, self.prefilter,
                                            self.glossary, f"{agent_name}. {static_description}".strip())
        # Turns in progress, by instruction_turn_id. Removed in aafter_agent, or by
        # _drop_stale_turns when a turn failed before reaching it.
        self._turns: dict[str, TurnContext] = {}
        self._ready = False
        self._init_lock = asyncio.Lock()

    @property
    def reply_model(self):
        """The `reply` route as a LangChain chat model: pass it to create_agent."""
        return self.llm.chat_model(self.routes.reply)

    # ── startup: enrichment + prefilter training (once) ──────────────────────
    async def ainit(self) -> None:
        async with self._init_lock:
            if self._ready:
                return
            if self.instructions:
                events.status("processing", "Preparing instructions")
                await enrich_instructions(self.llm, self.instructions, cache_path=self.enrichment_cache_path)
                await self.prefilter.train([i for i in self.instructions if i.enabled and not i.exact])
            self._ready = True

    # ── 1. before_agent: acknowledge, load context, select ────────────────────
    async def abefore_agent(self, state: InstructionState, runtime: Any) -> dict[str, Any] | None:
        await self.ainit()
        turn_id = uuid.uuid4().hex
        events.status("acknowledged")
        ctx = TurnContext(
            messages=list(state["messages"]),
            session=dict(state.get("instruction_session") or {}),
            state=dict(state),
            runtime_context=getattr(runtime, "context", None),
            reasoning_level=self.settings.reasoning_level,
        )
        self._drop_stale_turns()
        self._turns[turn_id] = ctx
        events.status("processing", "Thinking")

        started = time.perf_counter()
        try:
            ctx.context_values, _ = await asyncio.gather(self._load_values(ctx), self.selector.fill(ctx))
        except Exception as exc:  # fail open: answer with the general principles only
            events.emit("warning", where="selection", error=repr(exc))
        events.stage("prepared", ms=round((time.perf_counter() - started) * 1000))
        return {"instruction_turn_id": turn_id}

    async def _load_values(self, ctx: TurnContext) -> list[tuple[ContextValue, Any]]:
        out = []
        for cv in self.context_values:
            value = cv.value
            if callable(value):
                value = value(ctx)
                if inspect.isawaitable(value):
                    value = await value
            out.append((cv, value))
        return out

    def _drop_stale_turns(self) -> None:
        cutoff = time.monotonic() - self.settings.turn_ttl_seconds
        for turn_id in [t for t, c in self._turns.items() if c.started_at < cutoff]:
            del self._turns[turn_id]

    def _ctx(self, state: Any) -> TurnContext | None:
        return self._turns.get((state or {}).get("instruction_turn_id", ""))

    # ── 2. before_model: re-check after tools ─────────────────────────────────
    async def abefore_model(self, state: InstructionState, runtime: Any) -> dict[str, Any] | None:
        ctx = self._ctx(state)
        if ctx is None:
            return None
        ctx.messages = list(state["messages"])
        ctx.state = dict(state)
        if ctx.steps >= self.settings.max_steps and not ctx.giving_up:
            ctx.giving_up = True
            ctx.directives.append(
                "You have reached the maximum number of steps for this turn. Stop using tools and give the "
                "user your best final answer, saying plainly what you could not complete."
            )
        if ctx.steps > 0 and (set(ctx.executed_tools) - ctx.rechecked_after or ctx.tool_returned_instructions):
            try:
                await self.selector.update(ctx)
            except Exception as exc:
                events.emit("warning", where="recheck", error=repr(exc))
        return None

    # ── 3. wrap_model_call: one reasoning step ───────────────────────────────
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        ctx = self._ctx(request.state)
        if ctx is None:
            return await handler(request)

        tools_by_name = {n: t for t in request.tools if (n := _tool_name(t))}
        # Every step: the instructions in play change after tools, and a ToolGateMiddleware
        # outside this one may have opened or closed tools.
        self.selector.select_tools(ctx, list(tools_by_name))

        ctx.steps += 1
        retries = 0
        while True:
            req, decision = self._build_request(request, ctx, tools_by_name)
            started = time.perf_counter()
            response = await handler(req)
            ai = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
            self._emit_reply_call(ai, started)
            if ai is None:
                return response

            if ai.tool_calls and not ctx.giving_up:
                await self._handle_progress_message(ai, ctx, decision, tools_by_name)
                if self._needs_tool_check(ctx):
                    verdict = await check(
                        self.llm, "tools", render_conversation(ctx.messages, ctx.summary),
                        [e.instruction for e in ctx.matched],
                        "\n".join(f"{c['name']}({c['args']})" for c in ai.tool_calls),
                    )
                    if verdict.has_violation and retries < self.settings.max_check_retries:
                        ctx.step_notes = verdict.correction
                        retries += 1
                        continue
                ctx.step_notes = None
                events.status("processing", "Running tools")
                return response

            text = text_of(ai).strip()
            if (
                text
                and not ctx.giving_up
                and ctx.reasoning_level != ReasoningLevel.MIN
                and (ctx.check_reply or self.settings.check_reply)
            ):
                verdict = await check(self.llm, "reply", render_conversation(ctx.messages, ctx.summary),
                                      [e.instruction for e in ctx.matched], text)
                if verdict.has_violation:
                    if retries < self.settings.max_check_retries:
                        ctx.step_notes = verdict.correction
                        retries += 1
                        continue
                    # retries exhausted → give up: one last message, no tools, no check
                    ctx.giving_up = True
                    ctx.directives.append(
                        "Your previous drafts were repeatedly rejected by the instruction check. Briefly apologize "
                        "and tell the user you can't complete this right now; do not promise or claim anything."
                    )
                    continue
            ctx.step_notes = None
            if text:
                events.emit("message", text=text)
                ctx.last_visible_at = time.monotonic()
            return response

    def _build_request(self, request: ModelRequest, ctx: TurnContext,
                       tools_by_name: dict[str, Any]) -> tuple[ModelRequest, str | None]:
        by_id = self.selector.instructions
        # Everything in play: active set + always-in-prompt (LOW importance, bare
        # cross-referential) − blocked this turn. The same set decides "Only in" tools.
        playing = self.selector.in_play(ctx)
        in_play = [
            i for i in by_id.values()
            if not i.id.startswith("<tool-instruction")
            and i.id in playing
            and (i.then or i.tools)  # bare conditions are not instructions to follow
        ]
        terms = [self.glossary.terms[t] for t in ctx.terms if t in self.glossary.terms]
        if not ctx.rendered_term_ids:
            ctx.rendered_term_ids = {t.id for t in terms}
        fresh_terms = [t for t in terms if t.id not in ctx.rendered_term_ids]

        decision = None
        note = None
        mode = self.settings.progress_mode
        if not ctx.giving_up:
            if mode == "discourage":
                decision, note = "suppress", PROGRESS_NOTES["discourage"]
            elif mode == "encourage":
                now = time.monotonic()
                if ctx.last_visible_at is None:
                    decision = "initial"
                elif now - ctx.last_visible_at > self.settings.progress_interval_seconds:
                    decision = "interval"
                else:
                    decision = "suppress"
                note = PROGRESS_NOTES[decision].format(interval=self.settings.progress_interval_seconds)
            else:
                decision = "passthrough"
        if decision in ("initial", "interval", "passthrough"):
            # Don't pay for a sentence that a tool's own setting would throw away.
            own = [n for n in ctx.available_tools if _tool_progress(tools_by_name.get(n))[0] != "ai"]
            if own and len(own) == len(ctx.available_tools):
                note = PROGRESS_NOTES["discourage"]
            elif own and note:
                note = f"{note} Do not write that sentence when calling: {', '.join(own)}."

        system = system_instructions(
            agent_name=self.agent_name,
            agent_description=self._description(ctx),
            context_values=ctx.context_values,
            terms=[t for t in terms if t.id in ctx.rendered_term_ids],
            instruction_set=in_play,
            summary=ctx.summary,
        )
        matched = [] if ctx.giving_up else [e for e in ctx.matched if e.instruction.then or e.instruction.tools]
        step = step_instructions(
            matched=matched,
            overridden=[] if ctx.giving_up else ctx.overridden,
            fresh_terms=fresh_terms,
            progress_note=note,
            step_notes=ctx.step_notes,
            directives=ctx.directives,
        )
        if request.system_message is not None and text_of(request.system_message).strip():
            system = text_of(request.system_message) + "\n\n" + system

        tools = [] if ctx.giving_up else [tools_by_name[n] for n in ctx.available_tools if n in tools_by_name]
        events.stage("reply.step", step=ctx.steps, tools=[_tool_name(t) for t in tools],
                     selected=[e.instruction.id for e in ctx.matched], progress=decision, retry_note=bool(ctx.step_notes))
        return request.override(
            system_message=SystemMessage(content=[{"type": "text", "text": system}, {"type": "text", "text": step}]),
            tools=tools,
            tool_choice=None if not tools else request.tool_choice,
        ), decision

    def _description(self, ctx: TurnContext) -> str:
        if callable(self.agent_description):
            try:
                return self.agent_description(ctx)
            except Exception as exc:
                events.emit("warning", where="agent_description", error=repr(exc))
                return ""
        return self.agent_description

    def _emit_reply_call(self, ai: AIMessage | None, started: float) -> None:
        usage = (ai.usage_metadata or {}) if ai is not None else {}
        meta = (ai.response_metadata or {}) if ai is not None else {}
        events.emit(
            "model_call",
            route="reply",
            model=self.routes.reply.model or meta.get("model_name"),  # streamed chunks concatenate model_name
            ms=round((time.perf_counter() - started) * 1000),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            tool_calls=[c["name"] for c in (ai.tool_calls if ai is not None else [])],
        )

    async def _handle_progress_message(self, ai: AIMessage, ctx: TurnContext, decision: str | None,
                                       tools_by_name: dict[str, Any]) -> None:
        """Text the model wrote before its tool call is the progress message, unless the
        tools being called bring their own text or want none (their "progress" metadata).
        Emitted here, i.e. before the tools node runs."""
        text = text_of(ai).strip()
        allowed = decision in ("initial", "interval", "passthrough")
        settings = [_tool_progress(tools_by_name.get(c["name"])) for c in ai.tool_calls]
        own = next((t for mode, t in settings if mode == "text" and t), None)
        if allowed and own:
            ai.content = text = own
        elif all(mode != "ai" for mode, _ in settings):
            ai.content = ""
            if text:
                events.stage("progress_message.suppressed", text=text)
            return
        elif text:
            if not allowed:
                ai.content = ""  # runtime enforcement: suppress
                events.stage("progress_message.suppressed", text=text)
                return
            if decision != "passthrough":
                m = _SENTENCE_END.search(text)
                text = text[: m.end()].strip() if m else text
                ai.content = text
        elif allowed and self.settings.progress_fallback and decision != "passthrough":
            try:
                text = await fallback_progress_message(self.llm, render_conversation(ctx.messages, ctx.summary),
                                                       [dict(name=c["name"], args=c["args"]) for c in ai.tool_calls])
            except Exception as exc:
                events.emit("warning", where="progress_message", error=repr(exc))
                return
            ai.content = text
        else:
            return
        events.emit("progress_message", text=text, before_tools=[c["name"] for c in ai.tool_calls])
        ctx.last_visible_at = time.monotonic()

    def _needs_tool_check(self, ctx: TurnContext) -> bool:
        if ctx.reasoning_level == ReasoningLevel.MIN:
            return False
        return ctx.check_tool_calls or self.settings.check_tool_calls

    # ── 4. wrap_tool_call ─────────────────────────────────────────────────
    async def awrap_tool_call(self, request: ToolCallRequest,
                              handler: Callable[[ToolCallRequest], Awaitable[Any]]) -> Any:
        ctx = self._ctx(request.state)
        call = request.tool_call
        if ctx is not None and call["name"] not in ctx.available_tools:
            return refuse(call)  # closed this step ("Only in" a section that is not in play)
        events.emit("tool_call", name=call["name"], args=call["args"], id=call.get("id"))
        started = time.perf_counter()
        result = await handler(request)
        message = _tool_message(result)
        if message is not None:
            content = text_of(message)
            extra = {}
            if isinstance(result, Command) and isinstance(result.update, dict) and result.update.get("vars"):
                extra["vars"] = result.update["vars"]
            events.emit("tool_result", name=call["name"], id=call.get("id"), content=content[:4000],
                        ms=round((time.perf_counter() - started) * 1000), status=getattr(message, "status", None), **extra)
            if ctx is not None:
                ctx.executed_tools.append(call["name"])
                ctx.tool_outputs.append(content)
                artifact = getattr(message, "artifact", None)
                if isinstance(artifact, dict):
                    for payload in artifact.get("instructions", []):
                        ctx.tool_returned_instructions.append({**payload, "_tool": call["name"]})
        return result

    # ── 5. after_agent: ready, summary, pruning ───────────────────────────────
    async def aafter_agent(self, state: InstructionState, runtime: Any) -> dict[str, Any] | None:
        turn_id = state.get("instruction_turn_id", "")
        ctx = self._turns.pop(turn_id, None)
        if ctx is None:
            return None
        events.status("ready")
        update: dict[str, Any] = {}
        messages = list(state["messages"])
        ctx.messages = messages
        try:
            removals = await self._summarize_if_needed(ctx, messages)
            if removals:
                update["messages"] = removals
        except Exception as exc:
            events.emit("warning", where="summary", error=repr(exc))
        self.selector.prune(ctx)
        update["instruction_session"] = ctx.session
        return update

    async def _summarize_if_needed(self, ctx: TurnContext, messages: list[Any]) -> list[RemoveMessage]:
        tokens = sum(len(text_of(m)) for m in messages) // 4 + len(ctx.summary or "") // 4
        threshold = self.settings.summary_thresholds[ctx.reasoning_level]
        events.stage("summary.check", tokens=tokens, threshold=threshold)
        if tokens < threshold:
            return []
        keep = self.settings.summary_keep_last_messages
        # cut at a user message so tool calls and their results stay together
        cut = max((i for i, m in enumerate(messages[:-keep] if keep else messages) if isinstance(m, HumanMessage)), default=0)
        if cut <= 0:
            return []
        old = messages[:cut]
        ctx.session["summary"] = await summarize_history(self.llm, ctx.summary, render_conversation(old))
        # offsets of user messages shift after removal; reset the ones we track
        removed = sum(isinstance(m, HumanMessage) for m in old)
        for key in ("active_set", "evicted"):
            ctx.session[key] = {k: max(-1, v - removed) for k, v in ctx.session.get(key, {}).items()}
        ctx.session["glossary_offset"] = int(ctx.session.get("glossary_offset", -1)) - removed
        ctx.session["terms"] = {k: max(0, v - removed) for k, v in ctx.session.get("terms", {}).items()}
        events.stage("summary.done", removed_messages=len(old), summary=ctx.session["summary"])
        return [RemoveMessage(id=m.id) for m in old if getattr(m, "id", None)]
