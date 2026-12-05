"""ParlantMiddleware: Parlant 4's Compass turn pipeline as a LangChain AgentMiddleware.

    abefore_agent    acknowledged → Thinking → match (recall + rank + relationships) + glossary
    abefore_model    after a tool step: re-rank tool-gated rules, fold in tool-returned rules
    awrap_model_call system + step instructions, tool catalog, preamble BEFORE tools,
                     tool review / message review with regeneration, give-up
    awrap_tool_call  tool_call / tool_result events, tool-returned rules
    aafter_agent     ready, compaction, discovered-set pruning

See PARLANT_PIPELINE.md for the Parlant source each step comes from.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
import uuid
from typing import Any, Awaitable, Callable, Sequence

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from typing_extensions import NotRequired

from . import events
from .config import Effort, ModelRoutes, Settings
from .matcher import Matcher, TurnContext
from .openrouter import OpenRouter
from .prompts import PREAMBLE_NOTES, render_conversation, step_instructions, system_instructions, text_of
from .recall import GlossaryRecaller, RuleRecaller
from .stages import compact, fallback_preamble, index_rules, review
from .types import ContextVariable, Relationship, Rule, Term

_SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")


class ParlantState(AgentState):
    parlant_session: NotRequired[dict[str, Any]]
    parlant_turn_id: NotRequired[str]


def _tool_name(tool: Any) -> str | None:
    if hasattr(tool, "name"):
        return tool.name
    if isinstance(tool, dict):
        return tool.get("name") or (tool.get("function") or {}).get("name")
    return None


class ParlantMiddleware(AgentMiddleware[ParlantState]):
    state_schema = ParlantState

    def __init__(
        self,
        *,
        rules: Sequence[Rule],
        relationships: Sequence[Relationship] = (),
        terms: Sequence[Term] = (),
        context_variables: Sequence[ContextVariable] = (),
        agent_name: str = "the assistant",
        agent_description: str = "",
        routes: ModelRoutes | None = None,
        settings: Settings | None = None,
        api_key: str | None = None,
        consequential_tools: Sequence[str] = (),
        index_cache_path: str | None = None,
    ) -> None:
        super().__init__()
        self.routes = routes or ModelRoutes()
        self.settings = settings or Settings()
        self.llm = OpenRouter(self.routes, api_key=api_key)
        self.rules = list(rules)
        self.terms = list(terms)
        self.context_variables = list(context_variables)
        self.agent_name = agent_name
        self.agent_description = agent_description
        self.consequential = set(consequential_tools)
        self.index_cache_path = index_cache_path
        self.recaller = RuleRecaller(self.llm, self.settings)
        self.glossary = GlossaryRecaller(self.llm, self.settings, self.terms)
        self.matcher = Matcher(self.llm, self.settings, self.rules, relationships, self.recaller,
                               self.glossary, f"{agent_name}. {agent_description}")
        self._turns: dict[str, TurnContext] = {}
        self._tools_prepared: set[str] = set()
        self._ready = False
        self._init_lock = asyncio.Lock()

    @property
    def react_model(self):
        """The `react` route as a LangChain chat model: pass it to create_agent."""
        return self.llm.chat_model(self.routes.react)

    # ── startup: indexing + recaller training (Parlant does this at server start) ──
    async def ainit(self) -> None:
        async with self._init_lock:
            if self._ready:
                return
            events.status("processing", "Indexing rules")
            await index_rules(self.llm, self.rules, cache_path=self.index_cache_path)
            await self.recaller.train([r for r in self.rules if r.enabled])
            self._ready = True

    # ── 1. before_agent: acknowledge, load context, match ───────────────────
    async def abefore_agent(self, state: ParlantState, runtime: Any) -> dict[str, Any] | None:
        await self.ainit()
        turn_id = uuid.uuid4().hex
        events.status("acknowledged")
        ctx = TurnContext(
            messages=list(state["messages"]),
            session=dict(state.get("parlant_session") or {}),
            runtime_context=getattr(runtime, "context", None),
            effort=self.settings.effort,
        )
        self._turns[turn_id] = ctx
        events.status("processing", "Thinking")

        started = time.perf_counter()
        try:
            ctx.context_variables, _ = await asyncio.gather(self._load_variables(ctx), self.matcher.fill(ctx))
        except Exception as exc:  # fail open: answer with the general principles only
            events.emit("warning", where="matching", error=repr(exc))
        events.stage("prepared", ms=round((time.perf_counter() - started) * 1000))
        return {"parlant_turn_id": turn_id}

    async def _load_variables(self, ctx: TurnContext) -> list[tuple[ContextVariable, Any]]:
        out = []
        for var in self.context_variables:
            value = var.value
            if callable(value):
                value = value(ctx.runtime_context)
                if inspect.isawaitable(value):
                    value = await value
            out.append((var, value))
        return out

    def _ctx(self, state: Any) -> TurnContext | None:
        return self._turns.get((state or {}).get("parlant_turn_id", ""))

    # ── 2. before_model: re-evaluate after tools ───────────────────────────────
    async def abefore_model(self, state: ParlantState, runtime: Any) -> dict[str, Any] | None:
        ctx = self._ctx(state)
        if ctx is None:
            return None
        ctx.messages = list(state["messages"])
        if ctx.steps >= self.settings.max_steps and not ctx.giving_up:
            ctx.giving_up = True
            ctx.directives.append(
                "You have reached the maximum number of steps for this turn. Stop using tools and give the "
                "customer your best final answer, saying plainly what you could not complete."
            )
        if ctx.steps > 0 and (set(ctx.executed_tools) - ctx.reevaluated_after or ctx.tool_returned_rules):
            try:
                await self.matcher.update(ctx, ctx.all_tools)
            except Exception as exc:
                events.emit("warning", where="rematch", error=repr(exc))
        return None

    # ── 3. wrap_model_call: the ReAct step ───────────────────────────────────
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        ctx = self._ctx(request.state)
        if ctx is None:
            return await handler(request)

        tools_by_name = {n: t for t in request.tools if (n := _tool_name(t))}
        turn_id = request.state["parlant_turn_id"]
        if turn_id not in self._tools_prepared:
            ctx.all_tools = [t for t in request.tools if hasattr(t, "name")]
            try:
                await self.matcher.prepare_tools(ctx, ctx.all_tools)
            except Exception as exc:
                ctx.available_tools = list(tools_by_name)
                events.emit("warning", where="tool_selection", error=repr(exc))
            self._tools_prepared.add(turn_id)

        ctx.steps += 1
        restarts = 0
        while True:
            req, decision = self._build_request(request, ctx, tools_by_name)
            started = time.perf_counter()
            response = await handler(req)
            ai = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
            self._emit_react_call(ai, started)
            if ai is None:
                return response

            if ai.tool_calls and not ctx.giving_up:
                await self._handle_preamble(ai, ctx, decision)
                if self._needs_tool_review(ctx, ai, tools_by_name):
                    events.status("processing", "Evaluating tools")
                    verdict = await review(
                        self.llm, "tools", render_conversation(ctx.messages, ctx.summary),
                        [e.rule for e in ctx.matched],
                        "\n".join(f"{c['name']}({c['args']})" + (" [CONSEQUENTIAL]" if self._is_consequential(c["name"], tools_by_name) else "")
                                  for c in ai.tool_calls),
                    )
                    if verdict.breaches_or_discrepancies and restarts < self.settings.max_review_restarts:
                        ctx.step_notes = verdict.adjusted_reasoning
                        restarts += 1
                        continue
                ctx.step_notes = None
                events.status("processing", "Running tools")
                return response

            text = text_of(ai).strip()
            if (
                text
                and not ctx.giving_up
                and ctx.effort != Effort.MIN
                and (ctx.message_review or self.settings.message_review)
            ):
                verdict = await review(self.llm, "message", render_conversation(ctx.messages, ctx.summary),
                                       [e.rule for e in ctx.matched], text)
                if verdict.breaches_or_discrepancies:
                    if restarts < self.settings.max_review_restarts:
                        ctx.step_notes = verdict.adjusted_reasoning
                        restarts += 1
                        continue
                    # retries exhausted → give up (Parlant: forced final message, no tools, no review)
                    ctx.giving_up = True
                    ctx.directives.append(
                        "Your previous drafts were repeatedly rejected by policy review. Briefly apologize and tell "
                        "the customer you can't complete this right now; do not promise or claim anything."
                    )
                    continue
            ctx.step_notes = None
            if text:
                events.emit("message", text=text)
                ctx.last_visible_at = time.monotonic()
            return response

    def _build_request(self, request: ModelRequest, ctx: TurnContext, tools_by_name: dict[str, Any]) -> tuple[ModelRequest, str | None]:
        rules_by_id = self.matcher.rules
        # The full instruction set: discovered working set + always-rendered (LOW weight,
        # bare cross-referential) − excluded this turn.
        instruction_set = [
            r for r in rules_by_id.values()
            if not r.id.startswith("<tool-rule")
            and r.id not in ctx.excluded
            and (r.id in ctx.discovered or r.weight.name == "LOW" or self.matcher.statically_included(r))
        ]
        terms = [self.glossary.terms[t] for t in ctx.terms if t in self.glossary.terms]
        if not ctx.rendered_term_ids:
            ctx.rendered_term_ids = {t.id for t in terms}
        fresh_terms = [t for t in terms if t.id not in ctx.rendered_term_ids]

        decision = None
        note = None
        mode = self.settings.preamble_mode
        if not ctx.giving_up:
            if mode == "discourage":
                decision, note = "suppress", PREAMBLE_NOTES["discourage"]
            elif mode == "encourage":
                now = time.monotonic()
                if ctx.last_visible_at is None:
                    decision = "initial"
                elif now - ctx.last_visible_at > self.settings.preamble_interval_seconds:
                    decision = "interval"
                else:
                    decision = "suppress"
                note = PREAMBLE_NOTES[decision].format(interval=self.settings.preamble_interval_seconds)
            else:
                decision = "passthrough"

        system = system_instructions(
            agent_name=self.agent_name,
            agent_description=self.agent_description,
            context_variables=ctx.context_variables,
            terms=[t for t in terms if t.id in ctx.rendered_term_ids],
            instruction_set=instruction_set,
            summary=ctx.summary,
        )
        step = step_instructions(
            matched=[] if ctx.giving_up else ctx.matched,
            tool_rules={},
            deprioritized=[] if ctx.giving_up else ctx.deprioritized,
            fresh_terms=fresh_terms,
            preamble_note=note,
            step_notes=ctx.step_notes,
            directives=ctx.directives,
        )
        consequential = [n for n in ctx.available_tools if self._is_consequential(n, tools_by_name)]
        if consequential and not ctx.giving_up:
            step += f"\n\nCONSEQUENTIAL tools (confirm with the user before calling): {', '.join(consequential)}"
        if request.system_message is not None and text_of(request.system_message).strip():
            system = text_of(request.system_message) + "\n\n" + system

        tools = [] if ctx.giving_up else [tools_by_name[n] for n in ctx.available_tools if n in tools_by_name]
        events.stage("react.step", step=ctx.steps, tools=[_tool_name(t) for t in tools],
                     matched=[e.rule.id for e in ctx.matched], preamble=decision, retry_note=bool(ctx.step_notes))
        return request.override(
            system_message=SystemMessage(content=[{"type": "text", "text": system}, {"type": "text", "text": step}]),
            tools=tools,
            tool_choice=None if not tools else request.tool_choice,
        ), decision

    def _emit_react_call(self, ai: AIMessage | None, started: float) -> None:
        usage = (ai.usage_metadata or {}) if ai is not None else {}
        meta = (ai.response_metadata or {}) if ai is not None else {}
        events.emit(
            "model_call",
            route="react",
            model=meta.get("model_name") or self.routes.react.model,
            ms=round((time.perf_counter() - started) * 1000),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            tool_calls=[c["name"] for c in (ai.tool_calls if ai is not None else [])],
        )

    async def _handle_preamble(self, ai: AIMessage, ctx: TurnContext, decision: str | None) -> None:
        """Text the model wrote before its tool call is the preamble (Parlant 4).
        Emitted here, i.e. before the tools node runs."""
        text = text_of(ai).strip()
        allowed = decision in ("initial", "interval", "passthrough")
        if text:
            if not allowed:
                ai.content = ""  # runtime enforcement: suppress
                events.stage("preamble.suppressed", text=text)
                return
            if decision != "passthrough":
                m = _SENTENCE_END.search(text)
                text = text[: m.end()].strip() if m else text
                ai.content = text
        elif allowed and self.settings.preamble_fallback and decision != "passthrough":
            try:
                text = await fallback_preamble(self.llm, render_conversation(ctx.messages, ctx.summary),
                                               [dict(name=c["name"], args=c["args"]) for c in ai.tool_calls])
            except Exception as exc:
                events.emit("warning", where="preamble", error=repr(exc))
                return
            ai.content = text
        else:
            return
        events.emit("preamble", text=text, before_tools=[c["name"] for c in ai.tool_calls])
        ctx.last_visible_at = time.monotonic()

    def _is_consequential(self, name: str, tools_by_name: dict[str, Any]) -> bool:
        tool = tools_by_name.get(name)
        meta = getattr(tool, "metadata", None) or {}
        return name in self.consequential or bool(meta.get("consequential"))

    def _needs_tool_review(self, ctx: TurnContext, ai: AIMessage, tools_by_name: dict[str, Any]) -> bool:
        if ctx.effort == Effort.MIN:
            return False
        return (
            ctx.tool_review
            or self.settings.tool_review
            or any(self._is_consequential(c["name"], tools_by_name) for c in ai.tool_calls)
        )

    # ── 4. wrap_tool_call ─────────────────────────────────────────────────
    async def awrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[Any]]) -> Any:
        ctx = self._ctx(request.state)
        call = request.tool_call
        events.emit("tool_call", name=call["name"], args=call["args"], id=call.get("id"))
        started = time.perf_counter()
        result = await handler(request)
        if isinstance(result, ToolMessage):
            content = text_of(result)
            events.emit("tool_result", name=call["name"], id=call.get("id"), content=content[:4000],
                        ms=round((time.perf_counter() - started) * 1000), status=getattr(result, "status", None))
            if ctx is not None:
                ctx.executed_tools.append(call["name"])
                ctx.tool_outputs.append(content)
                artifact = getattr(result, "artifact", None)
                if isinstance(artifact, dict):
                    for payload in artifact.get("rules", []):
                        ctx.tool_returned_rules.append({**payload, "_tool": call["name"]})
        return result

    # ── 5. after_agent: ready, compaction, pruning ─────────────────────────────
    async def aafter_agent(self, state: ParlantState, runtime: Any) -> dict[str, Any] | None:
        turn_id = state.get("parlant_turn_id", "")
        ctx = self._turns.pop(turn_id, None)
        self._tools_prepared.discard(turn_id)
        if ctx is None:
            return None
        events.status("ready")
        update: dict[str, Any] = {}
        messages = list(state["messages"])
        ctx.messages = messages
        try:
            removals = await self._compact_if_needed(ctx, messages)
            if removals:
                update["messages"] = removals
        except Exception as exc:
            events.emit("warning", where="compaction", error=repr(exc))
        self.matcher.prune(ctx)
        update["parlant_session"] = ctx.session
        return update

    async def _compact_if_needed(self, ctx: TurnContext, messages: list[Any]) -> list[RemoveMessage]:
        tokens = sum(len(text_of(m)) for m in messages) // 4 + len(ctx.summary or "") // 4
        threshold = self.settings.compaction_thresholds[ctx.effort]
        events.stage("compaction.check", tokens=tokens, threshold=threshold)
        if tokens < threshold:
            return []
        keep = self.settings.compaction_keep_last_messages
        # cut at a customer message so tool calls and their results stay together
        cut = max((i for i, m in enumerate(messages[:-keep] if keep else messages) if isinstance(m, HumanMessage)), default=0)
        if cut <= 0:
            return []
        old = messages[:cut]
        ctx.session["summary"] = await compact(self.llm, ctx.summary, render_conversation(old))
        # offsets of customer messages shift after removal; reset the ones we track
        removed_customer = sum(isinstance(m, HumanMessage) for m in old)
        for key in ("discovered", "evicted"):
            ctx.session[key] = {k: max(-1, v - removed_customer) for k, v in ctx.session.get(key, {}).items()}
        ctx.session["glossary_offset"] = int(ctx.session.get("glossary_offset", -1)) - removed_customer
        ctx.session["terms"] = {k: max(0, v - removed_customer) for k, v in ctx.session.get("terms", {}).items()}
        events.stage("compaction.done", removed_messages=len(old), summary=ctx.session["summary"])
        return [RemoveMessage(id=m.id) for m in old if getattr(m, "id", None)]
