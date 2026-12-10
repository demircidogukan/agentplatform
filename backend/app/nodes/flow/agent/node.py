from __future__ import annotations

import uuid
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command
from pydantic import Field

from instruction_engine import InstructionMiddleware, Settings, ToolGateMiddleware, events, is_summary, text_of

from ....compiler.state import FlowState
from ....runtime.models import DECISIONS_API_ROLES, ENGINE_ROLES, ROLE_KINDS
from ....schema import EXIT_REASON, OUTPUTS, SECTIONS, Canvas, EngineModels, Loose, Node, VoiceSettings
from ....templating import base_context, check_syntax, evaluate, render, render_vars
from ...base import CONTINUE_NOTE, OPENING_NOTE, TASK_NOTE, FlowNode, GraphPart, output
from .canvas import build_behavior, check_canvas
from .prompt import SentRecorderMiddleware, UserPromptMiddleware
from .summary import KEEP, TRIGGER, HistorySummary, summary_message


class ExitRule(Loose):
    """One reason to leave right after selection, before the agent says anything."""
    id: str = ""
    name: str = ""  # written to state.exit when it is the one that holds
    when: str = ""  # Jinja boolean over the variables (the editor writes it for "section selected N times")
    section: str | None = None  # editor-only: the section counted, when the rule was picked that way
    times: int | None = None


class AgentData(Loose):
    title: str = "Agent"
    name: str = "Assistant"  # how the agent calls itself
    description: str = ""  # personality + general instructions (Jinja)
    prompt: str = ""  # what the model reads as this turn's user message (Jinja); empty = what the user said
    model: str | None = None  # ModelProfile id that writes the replies
    engine_models: EngineModels = Field(default_factory=EngineModels)  # the engine's other models
    max_steps: int = 10
    stream: bool = True  # send the reply token by token (interactive projects only)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)  # phone calls only
    # "shared": the agent reads the conversation as the user sees it (every box's messages).
    # "own": only the turns it answered itself; its history (and its summary) is kept in its session.
    history: Literal["shared", "own"] = "shared"
    canvas: Canvas = Field(default_factory=Canvas)
    # Checked in order right after selection; the first that holds ends the agent's run there and the
    # flow goes on along the one connection from the Select dot (a Router there reads state.exit).
    exits: list[ExitRule] = Field(default_factory=list)


EXIT = "select"  # the dot on the Select slice: leaves after selection, before the agent says anything


def exit_edges(edges: list[Any], node_id: str) -> list[Any]:
    """The connections leaving the agent's Select slice (one is allowed)."""
    return [e for e in edges if e.source == node_id and e.sourceHandle == EXIT]


class AgentNode(FlowNode):
    type = "agent"
    ends_turn = "an Agent"
    exit_handles = (EXIT,)
    Data = AgentData

    def compile(self, b, node: Node) -> GraphPart:
        data = AgentData.model_validate(node.data)
        rules = [r for r in data.exits if r.when.strip()]
        edge = next((e for e in exit_edges(b.project.flow.edges, node.id) if e.target in b.nodes), None)
        leaves = bool(rules and edge)  # conditions with nowhere to go do nothing (validation says so)
        land = b.landing(edge) if leaves else None
        replies_to = [t for h, t in b.targets.get(node.id, []) if h != EXIT]

        def exit_when(variables: dict[str, Any]) -> str | None:
            ctx = base_context(variables)
            for r in rules:
                try:
                    if evaluate(r.when, ctx):
                        return r.name or r.id or "exit"
                except Exception as exc:  # a broken condition never leaves
                    events.emit("warning", node=node.id, where="exit", rule=r.name, error=str(exc))
            return None
        behavior = build_behavior(data.canvas, b.var_types, b.project.id)
        model = b.models.chat(data.model, f"Agent '{data.title or node.id}'")
        interactive = b.project.interactive
        if interactive and data.stream:
            model.tags = ["chat", f"node:{node.id}"]
        engine_llm = b.models.engine_client(data.model, data.engine_models, f"Agent '{data.title or node.id}'")
        description_template = data.description

        def describe(ctx: Any) -> str:
            return render(description_template, base_context(ctx.vars))

        middleware = InstructionMiddleware(
            instructions=behavior.instructions,
            links=behavior.links,
            agent_name=data.name or "Assistant",
            agent_description=describe,
            settings=Settings(
                max_steps=data.max_steps,
                progress_messages=interactive,
            ),
            llm=engine_llm,
            text_renderer=render_vars,
            count_sections=SECTIONS,
            exit_when=exit_when if leaves else None,
        )
        # Every tool is given to the agent; the gate (outermost) decides which ones the model
        # is offered at each call, then the engine chooses among those.
        stack: list[Any] = [middleware]
        if behavior.tool_gates:
            stack.insert(0, ToolGateMiddleware(behavior.tool_gates, engine_llm, settings=middleware.settings,
                                               agent_description=data.name or "Assistant", text_renderer=render_vars))
        # Outermost: the history is shortened before anything else reads it for the model call.
        summarizer = b.models.chat(data.engine_models.summarizer, f"Agent '{data.title or node.id}', summarizer model")
        stack.insert(0, HistorySummary(summarizer, trigger=TRIGGER, keep=KEEP))
        stack.append(UserPromptMiddleware())  # inside the engine: the engine still reads the real message
        stack.append(SentRecorderMiddleware())  # innermost: sees the request as it is sent
        agent = create_agent(model, tools=behavior.tools, middleware=stack, name=node.id)

        own = data.history == "own"

        async def run(state: FlowState, config: RunnableConfig) -> dict[str, Any]:
            shared = list(state.get("messages") or [])
            current_vars = dict(state.get("vars") or {})
            session = dict((state.get("sessions") or {}).get(node.id) or {})
            if own:
                history, seen = list(session.pop("messages", None) or []), session.pop("seen", None)
                # This turn's user message, unless it is already in (an opening turn has none).
                said = next((m for m in reversed(shared) if isinstance(m, HumanMessage) and not is_summary(m)), None)
                if said is not None and said.id != seen:
                    history.append(said)
                    seen = said.id
            else:
                history = shared
            sent = list(history)
            if (old_summary := session.pop("summary", None)) and not any(is_summary(m) for m in sent):
                # Conversations summarized before the summary was a message: put it in the history.
                sent.insert(0, summary_message(old_summary))
            if not sent:
                note = OPENING_NOTE if interactive else TASK_NOTE
                sent.append(HumanMessage(id=f"continue-{uuid.uuid4().hex}", content=note))
            elif isinstance(sent[-1], AIMessage) and not sent[-1].tool_calls:
                # An earlier box (a question, an earlier reply…) spoke last: models need a user turn to
                # answer, so add a note for this run only (it is not kept in the conversation).
                sent.append(HumanMessage(id=f"continue-{uuid.uuid4().hex}", content=CONTINUE_NOTE))
            user_prompt = None
            if data.prompt.strip() and (text := render(data.prompt, base_context(current_vars)).strip()):
                # The message it stands in for: the last thing the user said, else the note above.
                target = next((m for m in reversed(history) if isinstance(m, HumanMessage) and not is_summary(m)), sent[-1])
                user_prompt = {"id": target.id, "text": text}
            result = await agent.ainvoke(
                {
                    "messages": sent,
                    "user_prompt": user_prompt,
                    "vars": current_vars,
                    "instruction_session": session,
                },
                config,
            )
            after = [m for m in result["messages"] if not str(m.id or "").startswith("continue-")]
            shared_ids = {m.id for m in shared}
            new_vars = result.get("vars") or {}
            changed = {k: v for k, v in new_vars.items() if k != OUTPUTS and current_vars.get(k, object()) != v}
            answer = next((text_of(m) for m in reversed(after)
                           if isinstance(m, AIMessage) and m.id not in shared_ids and not m.tool_calls), "")
            changed.update(output(node.id, answer.strip()))
            session = dict(result.get("instruction_session") or {})
            if own:
                # Its history stays with it; the conversation gets what it said (and its tool steps).
                session.update(messages=after, seen=seen)
                messages: list[Any] = [m for m in after if m.id not in shared_ids and not is_summary(m)
                                       and m.id not in {h.id for h in history}]
            elif shared_ids - {m.id for m in after} or any(is_summary(m) and m.id not in shared_ids for m in after):
                # The history was summarized: the summary goes first, so write the list anew
                # (removals plus appends would put it after the messages that were kept).
                messages = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *after]
            else:
                messages = [m for m in after if m.id not in shared_ids]
            update = {
                "messages": messages,
                "vars": changed,
                "sessions": {node.id: session},
            }
            if not leaves:
                return update
            # Left from the Select slice: say why (state.exit) and go on along that connection;
            # otherwise state.exit is emptied and the flow goes to what follows a reply.
            left = result.get("agent_exit")
            changed[EXIT_REASON] = left or ""
            return Command(update=update, goto=[land] if left else (replies_to or END))

        if not leaves:
            return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))
        # Command decides at run time, like a router: no drawn edges are added (no exits).
        targets = tuple(dict.fromkeys([*replies_to, land])) or (END,)
        return GraphPart([(node.id, run, targets)])

    def validate(self, v, node_id: str, data: AgentData) -> None:
        v.check_model(data.model, node_id, "Conversation model")
        for role in ENGINE_ROLES:
            v.check_model(getattr(data.engine_models, role), node_id, f"{role.title()} model",
                          kinds=ROLE_KINDS[role], decisions_api=role in DECISIONS_API_ROLES)
        if (msg := check_syntax(data.description)):
            v.err(f"Description: {msg}", node_id)
        if (msg := check_syntax(data.prompt)):
            v.err(f"User prompt: {msg}", node_id)
        check_canvas(v, node_id, data.canvas)
        for e in v.out_edges.get(node_id, []):
            if e.sourceHandle not in (None, EXIT):
                v.err(f"A connection leaves from an unknown dot '{e.sourceHandle}'", node_id)
        names: set[str] = set()
        for r in data.exits:
            label = r.name.strip() or "(no name)"
            if not r.name.strip():
                v.err("An exit condition needs a name: it is what state.exit says", node_id)
            elif r.name in names:
                v.err(f"Exit condition '{r.name}' is there twice", node_id)
            names.add(r.name)
            if not r.when.strip():
                v.err(f"Exit condition '{label}' has no condition yet", node_id)
            elif (msg := check_syntax(r.when, expression=True)):
                v.err(f"Exit condition '{label}': {msg}", node_id)
        leaving = exit_edges(v.project.flow.edges, node_id)
        if len(leaving) > 1:
            v.err("Only one connection can leave from Select: send it to a Router to choose by state.exit", node_id)
        if leaving and not data.exits:
            v.err("Something is connected to the Select dot but there is no exit condition: add one in Select", node_id)
        if data.exits and not leaving:
            v.warn("There are exit conditions but nothing is connected to the Select dot: the agent never leaves", node_id)
        for e in leaving:
            target = v.nodes.get(e.target)
            if target is not None and target.type == "response":
                v.warn("The connection from Select goes straight to the Response block: the turn ends with nothing said", node_id)


NODE = AgentNode()
