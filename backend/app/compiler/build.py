"""Project → compiled LangGraph.

Every flow box becomes a graph node named by its box id. Router decides where to
go next with `Command(goto=...)`; every other box follows its drawn
connections (several connections = parallel branches); a box with none ends the turn.
A box that runs saves what it produced in vars["nodes"][<box id>] and writes no variable
(only Set variables, tools and State do).
A Replies box becomes one graph node per row, so each incoming connection gets its own text.
Each user message runs the flow once from the State box (as does opening a
conversation without a message), except when an "Ask the user" box is
waiting: then the message is its answer and the flow continues from there.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field, create_model

from instruction_engine import InstructionMiddleware, ReasoningLevel, Settings, ToolGateMiddleware, events, text_of

from ..runtime.models import Models
from ..schema import (
    OUTPUTS,
    AgentData,
    HumanInputData,
    LLMData,
    Node,
    OutputField,
    Project,
    RepliesData,
    ResponseData,
    RouterData,
    SetStateData,
    StateData,
)
from ..templating import base_context, coerce, evaluate, render
from .agent_canvas import build_behavior
from .state import FlowState, apply_updates
from .validate import has_errors, validate

WAIT = "__wait"  # suffix of the graph node where an "Ask the user" box waits
ROW = "__row__"  # <replies box id>__row__<row id>: the graph node of one reply
CONTINUE_NOTE = ("(No new user message. Continue the conversation from your last message above: "
                 "follow your instructions for this point of the conversation.)")
OPENING_NOTE = ("(No user message yet: the conversation was just opened. "
                "Speak first, following your instructions.)")
TASK_NOTE = "(There is no input message. Do your task following your instructions.)"

_PY = {"string": str, "number": float, "integer": int, "boolean": bool, "json": Any}


class CompileError(ValueError):
    def __init__(self, issues: list) -> None:
        super().__init__("; ".join(i.message for i in issues if i.level == "error"))
        self.issues = issues


def _model_name(model: Any) -> str:
    return getattr(model, "model_name", None) or getattr(model, "model", None) or ""


def agent_streams(data: AgentData) -> bool:
    """A checked reply is not streamed: the user would see drafts the check rejects."""
    checked = data.check_replies or any(
        n.type == "instruction" and n.data.get("check_reply") for n in data.canvas.nodes)
    return data.stream and not checked


def _ctx(state: FlowState) -> dict[str, Any]:
    return base_context(state.get("vars") or {})


def _output(node_id: str, value: Any) -> dict[str, Any]:
    """The `vars` update that records a box's output; merge_vars keeps the other boxes'."""
    return {OUTPUTS: {node_id: value}}


class FlowBuilder:
    def __init__(self, project: Project, models: Models, runtime_dir: Path) -> None:
        self.project = project
        self.models = models
        self.runtime_dir = runtime_dir
        self.nodes = {n.id: n for n in project.flow.nodes}
        self.targets: dict[str, list[tuple[str | None, str]]] = {}
        for e in project.flow.edges:
            if e.source in self.nodes and e.target in self.nodes:
                target = e.target
                if self.nodes[target].type == "replies":
                    target = f"{target}{ROW}{e.targetHandle}"
                self.targets.setdefault(e.source, []).append((e.sourceHandle, target))
        entry = next(n for n in project.flow.nodes if n.type == "state")
        self.entry = entry
        self.state_data = StateData.model_validate(entry.data)
        self.var_types = {v.name: v.type for v in self.state_data.variables}

    def next_of(self, node_id: str, handle: str | None = None) -> list[str]:
        return [t for h, t in self.targets.get(node_id, []) if handle is None or h == handle]

    # ── boxes ────────────────────────────────────────────────────────────────
    def state_node(self, node: Node):
        data = self.state_data

        async def run(state: FlowState) -> dict[str, Any]:
            current = state.get("vars") or {}
            defaults = {v.name: coerce(v.default, v.type) for v in data.variables if v.name not in current}
            messages = state.get("messages") or []
            said = text_of(messages[-1]) if messages and isinstance(messages[-1], HumanMessage) else ""
            return {"vars": {**defaults, **_output(node.id, said)}}

        return run, self.next_of(node.id)

    def agent_node(self, node: Node):
        data = AgentData.model_validate(node.data)
        behavior = build_behavior(data.canvas, self.var_types, self.project.id)
        model = self.models.chat(data.model, f"Agent '{data.title or node.id}'")
        interactive = self.project.interactive
        if interactive and agent_streams(data):
            model.tags = ["chat", f"node:{node.id}"]
        engine_llm = self.models.engine_client(data.model, data.engine_models)
        description_template = data.description

        def describe(ctx: Any) -> str:
            return render(description_template, base_context(ctx.vars))

        middleware = InstructionMiddleware(
            instructions=behavior.instructions,
            links=behavior.links,
            terms=behavior.terms,
            context_values=behavior.context_values,
            agent_name=data.name or "Assistant",
            agent_description=describe,
            settings=Settings(
                reasoning_level=ReasoningLevel[data.reasoning_level.upper()],
                max_steps=data.max_steps,
                progress_mode=data.progress_messages if interactive else "discourage",
                check_reply=data.check_replies,
                check_tool_calls=data.check_tool_calls,
            ),
            llm=engine_llm,
            consequential_tools=behavior.consequential,
            enrichment_cache_path=str(self.runtime_dir / "enrichment.json"),
        )
        # Every tool is given to the agent; the gate (outermost) decides which ones the model
        # is offered at each call, then the engine chooses among those.
        stack: list[Any] = [middleware]
        if behavior.tool_gates:
            stack.insert(0, ToolGateMiddleware(behavior.tool_gates, engine_llm, settings=middleware.settings,
                                               agent_description=data.name or "Assistant"))
        agent = create_agent(model, tools=behavior.tools, middleware=stack, name=node.id)

        async def run(state: FlowState, config: RunnableConfig) -> dict[str, Any]:
            before = list(state.get("messages") or [])
            current_vars = dict(state.get("vars") or {})
            sent = list(before)
            if not sent:
                note = OPENING_NOTE if interactive else TASK_NOTE
                sent.append(HumanMessage(id=f"continue-{uuid.uuid4().hex}", content=note))
            elif isinstance(sent[-1], AIMessage) and not sent[-1].tool_calls:
                # An earlier box (a question, an earlier reply…) spoke last: models need a user turn to
                # answer, so add a note for this run only (it is not kept in the conversation).
                sent.append(HumanMessage(id=f"continue-{uuid.uuid4().hex}", content=CONTINUE_NOTE))
            result = await agent.ainvoke(
                {
                    "messages": sent,
                    "vars": current_vars,
                    "instruction_session": (state.get("sessions") or {}).get(node.id, {}),
                },
                config,
            )
            after = [m for m in result["messages"] if not str(m.id or "").startswith("continue-")]
            before_ids = {m.id for m in before}
            after_ids = {m.id for m in after}
            new_vars = result.get("vars") or {}
            changed = {k: v for k, v in new_vars.items() if k != OUTPUTS and current_vars.get(k, object()) != v}
            answer = next((text_of(m) for m in reversed(after)
                           if isinstance(m, AIMessage) and m.id not in before_ids and not m.tool_calls), "")
            changed.update(_output(node.id, answer.strip()))
            return {
                "messages": [RemoveMessage(id=i) for i in before_ids - after_ids if i]
                + [m for m in after if m.id not in before_ids],
                "vars": changed,
                "sessions": {node.id: result.get("instruction_session") or {}},
            }

        return run, self.next_of(node.id)

    def _messages_for(self, state: FlowState, system: str, prompt: str, history: bool) -> list[AnyMessage]:
        ctx = _ctx(state)
        out: list[AnyMessage] = []
        if system.strip():
            out.append(SystemMessage(content=render(system, ctx)))
        if history:
            for m in state.get("messages") or []:
                if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip()):
                    out.append(m)
        if prompt.strip():
            text = render(prompt, ctx)
        else:  # nothing written: send what the user said
            said = [m for m in state.get("messages") or [] if isinstance(m, HumanMessage)]
            if history and out and isinstance(out[-1], HumanMessage):
                return out  # the conversation already ends with it
            text = text_of(said[-1]) if said else ""
        out.append(HumanMessage(content=text or (OPENING_NOTE if self.project.interactive else TASK_NOTE)))
        return out

    def llm_node(self, node: Node):
        data = LLMData.model_validate(node.data)
        model = self.models.chat(data.model, f"LLM call '{data.title or node.id}'")
        structured = None
        if data.output == "json":
            schema = _schema(f"{node.id}_output", data.fields)
            structured = model.with_structured_output(schema, method="function_calling")

        async def run(state: FlowState, config: RunnableConfig) -> dict[str, Any]:
            messages = self._messages_for(state, data.system, data.prompt, data.include_history)
            events.emit("status", node=node.id, status="processing", message="Thinking")
            if structured is not None:
                started = time.perf_counter()
                result = await structured.ainvoke(messages, config)
                events.emit("model_call", node=node.id, route="llm_call", model=_model_name(model),
                            ms=round((time.perf_counter() - started) * 1000))
                values = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                kinds = {f.name: f.type for f in data.fields}
                values = {k: coerce(v, kinds.get(k, "string")) for k, v in values.items()}
                events.emit("node_output", node=node.id, output=values)
                return {"vars": _output(node.id, values)}
            started = time.perf_counter()
            reply = await model.ainvoke(messages, config)
            usage = getattr(reply, "usage_metadata", None) or {}
            events.emit("model_call", node=node.id, route="llm_call", model=_model_name(model),
                        ms=round((time.perf_counter() - started) * 1000),
                        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
            text = text_of(reply).strip()
            events.emit("node_output", node=node.id, output=text)
            return {"vars": _output(node.id, text)}

        return run, self.next_of(node.id)

    def router_node(self, node: Node):
        data = RouterData.model_validate(node.data)
        ids = [r.id for r in data.routes]
        labels = {r.id: r.label or r.id for r in data.routes}
        destinations = {h: self.next_of(node.id, h) for h in [*ids, "else"]}
        classifier = decider = embedder = None
        examples = {r.id: [s.strip() for s in r.examples if s.strip()] for r in data.routes}
        if data.mode == "similarity":
            embedder = self.models.embedding_client(data.embedding_model, f"Router '{data.title or node.id}'")
        if data.mode == "llm" and self.models.get(data.model, f"Router '{data.title or node.id}'").decisions_api:
            decider = self.models.decision_client(data.model, f"Router '{data.title or node.id}'")
        elif data.mode == "llm":
            model = self.models.chat(data.model, f"Router '{data.title or node.id}'")
            choices = tuple([*ids, "else"])
            # Only the route id: no free-text reason, so the call stays short and fast.
            schema = create_model(
                f"{node.id}_route",
                route=(Literal[choices], Field(description="The id of the route that fits best")),  # type: ignore[valid-type]
            )
            classifier = model.with_structured_output(schema, method="function_calling")

        async def run(state: FlowState, config: RunnableConfig) -> Command:
            chosen, why = "else", ""
            transcript = "\n".join(
                f"{'user' if isinstance(m, HumanMessage) else 'agent'}: {text_of(m)}"
                for m in [m for m in state.get("messages") or []
                          if isinstance(m, (HumanMessage, AIMessage)) and text_of(m).strip()][-data.history:])
            if embedder is not None:
                said = next((text_of(m) for m in reversed(state.get("messages") or [])
                             if isinstance(m, HumanMessage)), "")
                try:
                    found = await asyncio.gather(*(embedder.similarity(said, examples[i]) for i in ids))
                    scores = dict(zip(ids, found))
                    best = max(scores, key=scores.get, default=None)
                    if best:
                        if scores[best] >= data.threshold:
                            chosen = best
                        why = f"Closest: {labels[best]} {scores[best]:.2f} (threshold {data.threshold:.2f})"
                except Exception as exc:
                    events.emit("warning", node=node.id, where="router", error=str(exc))
            elif decider is not None:
                # One yes/no question per route; the likeliest wins if it is at least even odds.
                answers = await decider.decide(
                    {"role": "Choose where this conversation goes next.", "conversation": transcript},
                    {r.id: {"type": "noul", "instructions": {
                        "route": f"{r.label}. {r.description}".strip(),
                        "question": "Does the `route` fit where the conversation should go next?"}}
                     for r in data.routes},
                    route_name="router")
                scores = {i: float((answers.get(i) or {}).get("noul", 0.0)) for i in ids}
                best = max(scores, key=scores.get, default=None)
                if best and scores[best] >= 0.5:
                    chosen = best
            elif classifier is not None:
                options = "\n".join(f"- {r.id}: {r.label}. {r.description}".strip() for r in data.routes)
                prompt = (
                    "Choose where this conversation goes next.\n\n"
                    f"Routes:\n{options}\n- else: none of the above fits\n\n"
                    + "Conversation:\n"
                    + transcript
                )
                started = time.perf_counter()
                result = await classifier.ainvoke([HumanMessage(content=prompt)], config)
                events.emit("model_call", node=node.id, route="router", model=_model_name(model),
                            ms=round((time.perf_counter() - started) * 1000))
                chosen = result.route
            else:
                ctx = _ctx(state)
                for r in data.routes:
                    try:
                        if r.expression.strip() and evaluate(r.expression, ctx):
                            chosen = r.id
                            break
                    except Exception as exc:
                        events.emit("warning", node=node.id, where="router", route=r.id, error=str(exc))
            label = labels.get(chosen, "else")
            events.emit("route", node=node.id, route=chosen, label=label, why=why or None)
            return Command(update={"vars": _output(node.id, {"route": chosen, "label": label})},
                           goto=destinations.get(chosen) or END)

        return run, [t for ts in destinations.values() for t in ts]

    def set_state_node(self, node: Node):
        data = SetStateData.model_validate(node.data)

        async def run(state: FlowState) -> dict[str, Any]:
            current = dict(state.get("vars") or {})
            changed = apply_updates(data.updates, current, self.var_types)
            events.emit("node_output", node=node.id, output=changed)
            return {"vars": {**changed, **_output(node.id, changed)}}

        return run, self.next_of(node.id)

    def reply_row(self, box_id: str, source: str):
        async def run(state: FlowState) -> dict[str, Any]:
            text = render(source, _ctx(state)).strip()
            if not text:
                return {}
            events.emit("message", node=box_id, text=text)
            return {"messages": [AIMessage(content=text, name=box_id)], "vars": _output(box_id, text)}

        return run

    def human_input_node(self, node: Node):
        """Two graph nodes: <id> sends the question, <id>__wait pauses until the next message."""
        data = HumanInputData.model_validate(node.data)
        successors = self.next_of(node.id)

        async def ask(state: FlowState) -> Command:
            text = render(data.prompt, _ctx(state)).strip()
            update: dict[str, Any] = {}
            if text:
                events.emit("message", node=node.id, text=text)
                update["messages"] = [AIMessage(content=text, name=node.id)]
            return Command(update=update, goto=node.id + WAIT)

        async def wait(state: FlowState) -> dict[str, Any]:
            answer = interrupt({"node": node.id, "prompt": data.prompt})
            text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
            return {"messages": [HumanMessage(content=text)], "vars": _output(node.id, text)}

        return (ask, wait), successors

    def response_node(self, node: Node):
        ResponseData.model_validate(node.data)

        async def run(state: FlowState) -> dict[str, Any]:
            return {}

        return run, []

    # ── graph ────────────────────────────────────────────────────────────────
    def build(self) -> StateGraph:
        graph = StateGraph(FlowState)
        factories = {"state": self.state_node, "agent": self.agent_node, "llm": self.llm_node,
                     "router": self.router_node, "response": self.response_node, "set_state": self.set_state_node,
                     "human_input": self.human_input_node}
        commanding = {"router"}
        replies = {n.id: RepliesData.model_validate(n.data).replies
                   for n in self.project.flow.nodes if n.type == "replies"}
        for node in self.project.flow.nodes:
            if node.type == "replies":
                for row in replies[node.id]:
                    graph.add_node(f"{node.id}{ROW}{row.id}", self.reply_row(node.id, row.text))
                continue
            fn, successors = factories[node.type](node)
            if node.type in commanding:
                graph.add_node(node.id, fn, destinations=tuple(dict.fromkeys(successors)) or (END,))
            elif node.type == "human_input":
                ask, wait = fn
                graph.add_node(node.id, ask, destinations=(node.id + WAIT, *dict.fromkeys(successors or [END])))
                graph.add_node(node.id + WAIT, wait)
            else:
                graph.add_node(node.id, fn)
        graph.add_edge(START, self.entry.id)
        for node in self.project.flow.nodes:
            if node.type in commanding:
                continue
            if node.type == "human_input":
                sources = [node.id + WAIT]
            elif node.type == "replies":
                sources = [f"{node.id}{ROW}{row.id}" for row in replies[node.id]]
            else:
                sources = [node.id]
            successors = [] if node.type == "response" else self.next_of(node.id)
            for source in sources:
                for target in dict.fromkeys(successors):
                    graph.add_edge(source, target)
                if not successors:
                    graph.add_edge(source, END)
        return graph


def _schema(name: str, fields: list[OutputField]):
    spec: dict[str, Any] = {}
    for f in fields:
        typ: Any = Literal[tuple(f.enum)] if f.enum else _PY.get(f.type, str)  # type: ignore[valid-type]
        spec[f.name] = (typ, Field(..., description=f.description or None))
    return create_model(name, **spec)


def compile_project(project: Project, models: Models, runtime_dir: Path, checkpointer: Any = None):
    issues = validate(project, models)
    if has_errors(issues):
        raise CompileError(issues)
    graph = FlowBuilder(project, models, runtime_dir).build()
    return graph.compile(checkpointer=checkpointer, name=project.id)
