from __future__ import annotations

import uuid
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import Field

from instruction_engine import InstructionMiddleware, Settings, ToolGateMiddleware, is_summary, text_of

from ....compiler.state import FlowState
from ....runtime.models import DECISIONS_API_ROLES, ENGINE_ROLES, ROLE_KINDS
from ....schema import OUTPUTS, Canvas, EngineModels, Loose, Node
from ....templating import base_context, check_syntax, render, render_vars
from ...base import CONTINUE_NOTE, OPENING_NOTE, TASK_NOTE, FlowNode, GraphPart, output
from .canvas import build_behavior, check_canvas
from .prompt import SentRecorderMiddleware, UserPromptMiddleware
from .summary import KEEP, TRIGGER, HistorySummary, summary_message


class AgentData(Loose):
    title: str = "Agent"
    name: str = "Assistant"  # how the agent calls itself
    description: str = ""  # personality + general instructions (Jinja)
    prompt: str = ""  # what the model reads as this turn's user message (Jinja); empty = what the user said
    model: str | None = None  # ModelProfile id that writes the replies
    engine_models: EngineModels = Field(default_factory=EngineModels)  # the engine's other models
    max_steps: int = 10
    progress_messages: Literal["encourage", "discourage", "passthrough"] = "encourage"
    stream: bool = True  # send the reply token by token (interactive projects only)
    # "shared": the agent reads the conversation as the user sees it (every box's messages).
    # "own": only the turns it answered itself; its history (and its summary) is kept in its session.
    history: Literal["shared", "own"] = "shared"
    canvas: Canvas = Field(default_factory=Canvas)


class AgentNode(FlowNode):
    type = "agent"
    ends_turn = "an Agent"
    Data = AgentData

    def compile(self, b, node: Node) -> GraphPart:
        data = AgentData.model_validate(node.data)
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
                progress_mode=data.progress_messages if interactive else "discourage",
            ),
            llm=engine_llm,
            text_renderer=render_vars,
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
            return {
                "messages": messages,
                "vars": changed,
                "sessions": {node.id: session},
            }

        return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))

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


NODE = AgentNode()
