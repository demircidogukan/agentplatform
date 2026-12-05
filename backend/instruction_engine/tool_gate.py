"""ToolGateMiddleware: opens and closes an agent's tools turn by turn.

The agent is created with every tool (create_agent needs them all up front so its
tool node can run them). This middleware then decides, per model call, which of them
the model is offered:

    always      always offered (the default for a tool without a gate)
    predicate   a check over the conversation variables; evaluated at every model
                call, so a tool that changes a variable can open or close another
                one within the same turn
    ai          a model decides, once per turn, whether the situation holds
    similarity  the last user message is close enough to an example, once per turn

    abefore_agent    ai + similarity decisions for this turn
    awrap_model_call request.override(tools=<open ones>)
    awrap_tool_call  a call to a closed tool is refused (the model saw it earlier,
                     or invented it) instead of being run

Put it before InstructionMiddleware in the middleware list: it is then the outer
wrapper, and the instruction engine only chooses among the open tools.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Sequence

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import HumanMessage, ToolMessage
from typing_extensions import NotRequired

from . import events
from .config import Settings
from .definitions import Instruction, Similarity, TextRenderer, filled_with
from .llm_client import LLMClient
from .prompts import decision_question, decision_state, relevance_prompt, render_conversation, text_of
from .selection import RelevanceSchema

GateMode = Literal["always", "predicate", "ai", "similarity"]


@dataclass(frozen=True)
class ToolGate:
    tool: str
    mode: GateMode = "always"
    predicate: Callable[[dict[str, Any]], bool] | None = None  # gets the conversation variables
    condition: str | None = None  # ai
    similar: Similarity | None = None  # similarity


class ToolGateState(AgentState):
    # ai / similarity verdicts of this turn: tool name → open. The agent state lives
    # for one invocation (one turn), so nothing carries over to the next turn.
    tool_gate: NotRequired[dict[str, bool]]


def _name(tool: Any) -> str | None:
    if hasattr(tool, "name"):
        return tool.name
    if isinstance(tool, dict):
        return tool.get("name") or (tool.get("function") or {}).get("name")
    return None


class ToolGateMiddleware(AgentMiddleware[ToolGateState]):
    state_schema = ToolGateState

    def __init__(self, gates: Sequence[ToolGate], llm: LLMClient, *, settings: Settings | None = None,
                 agent_description: str = "", text_renderer: TextRenderer | None = None) -> None:
        super().__init__()
        self.gates = {g.tool: g for g in gates if g.mode != "always"}
        self.llm = llm
        self.settings = settings or Settings()
        self.agent_description = agent_description
        self.text_renderer = text_renderer  # renders an ai gate's condition with the variables

    # ── once per turn: ai + similarity ───────────────────────────────────────
    async def abefore_agent(self, state: ToolGateState, runtime: Any) -> dict[str, Any] | None:
        ai = [g for g in self.gates.values() if g.mode == "ai"]
        similar = [g for g in self.gates.values() if g.mode == "similarity"]
        if not (ai or similar):
            return None
        messages = list(state["messages"])
        verdicts: dict[str, bool] = {}
        with filled_with(self.text_renderer, state.get("vars") or {}):
            results = await asyncio.gather(self._ai(ai, messages), self._similarity(similar, messages))
        for part in results:
            verdicts.update(part)
        return {"tool_gate": verdicts}

    async def _ai(self, gates: list[ToolGate], messages: list[Any]) -> dict[str, bool]:
        if not gates:
            return {}
        conversation = render_conversation(messages)
        # The same yes/no as an "AI decides" Condition box: a bare "when" instruction.
        asks = {g.tool: Instruction(id=f"tool:{g.tool}", when=g.condition) for g in gates}
        out: dict[str, bool] = {}
        why: dict[str, str] = {}
        try:
            if self.llm.routes.batch_relevance is not None:
                answers = await self.llm.decide(
                    decision_state(conversation, self.agent_description),
                    {name: decision_question(ins) for name, ins in asks.items()},
                    route_name="tool_gate.batch",
                )
                for name in asks:
                    p = float(answers.get(name, {}).get("noul", 0.0))
                    out[name] = p >= self.settings.batch_probability_threshold
                    why[name] = f"{p:.0%}"
            else:
                async def one(name: str, ins: Instruction) -> None:
                    res = await self.llm.schematic("tool_gate", self.llm.routes.relevance, RelevanceSchema,
                                                   relevance_prompt(conversation, ins, with_tldr=False))
                    out[name] = res.s >= self.settings.relevance_score_threshold
                    why[name] = f"{res.s}/5"

                await asyncio.gather(*(one(n, i) for n, i in asks.items()))
        except Exception as exc:  # closed on failure: gated tools are the sensitive ones
            events.emit("warning", where="tool_gate", error=repr(exc))
            return {g.tool: False for g in gates}
        events.stage("tools.gate.ai", results=[{"tool": n, "open": out.get(n, False), "score": why.get(n)} for n in asks])
        return out

    async def _similarity(self, gates: list[ToolGate], messages: list[Any]) -> dict[str, bool]:
        if not gates:
            return {}
        # Notes the host adds for one run ("continue-…") are not something the user said.
        said = next((text_of(m) for m in reversed(messages)
                     if isinstance(m, HumanMessage) and not str(m.id or "").startswith("continue-")), "")

        async def score(g: ToolGate) -> float:
            try:
                return await self.llm.similarity(said, g.similar.examples if g.similar else ())
            except Exception as exc:
                events.emit("warning", where="tool_gate.similarity", tool=g.tool, error=str(exc))
                return 0.0

        scores = await asyncio.gather(*(score(g) for g in gates))
        out = {g.tool: bool(g.similar) and s >= g.similar.threshold for g, s in zip(gates, scores)}
        events.stage("tools.gate.similarity", results=[
            {"tool": g.tool, "open": out[g.tool], "score": round(s, 3)} for g, s in zip(gates, scores)])
        return out

    # ── per call ─────────────────────────────────────────────────────────────
    def is_open(self, name: str, state: Any) -> bool:
        gate = self.gates.get(name)
        if gate is None:
            return True
        if gate.mode == "predicate":
            try:
                return bool(gate.predicate((state or {}).get("vars") or {})) if gate.predicate else True
            except Exception as exc:
                events.emit("warning", where="tool_gate.predicate", tool=name, error=str(exc))
                return False
        return bool(((state or {}).get("tool_gate") or {}).get(name, False))

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        if not self.gates:
            return await handler(request)
        tools, closed = [], []
        for t in request.tools:
            name = _name(t)
            if name is None or self.is_open(name, request.state):
                tools.append(t)
            else:
                closed.append(name)
        events.stage("tools.gate", open=[_name(t) for t in tools], closed=closed)
        return await handler(request.override(tools=tools, tool_choice=request.tool_choice if tools else None))

    async def awrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[Any]]) -> Any:
        call = request.tool_call
        if self.is_open(call["name"], request.state):
            return await handler(request)
        return refuse(call)


def refuse(call: dict[str, Any]) -> ToolMessage:
    """The answer to a call of a tool that is closed this step: an error the model reads,
    instead of running it. Shown like any other call."""
    content = f"Error: the tool `{call['name']}` is not available right now. Do not call it; continue without it."
    events.emit("tool_call", name=call["name"], args=call["args"], id=call.get("id"))
    events.emit("tool_result", name=call["name"], id=call.get("id"), content=content, ms=0, status="error")
    events.stage("tools.refused", tool=call["name"])
    return ToolMessage(content=content, tool_call_id=call.get("id") or "", name=call["name"], status="error")
