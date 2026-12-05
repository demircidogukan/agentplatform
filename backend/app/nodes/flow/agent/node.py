from __future__ import annotations

import uuid
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from pydantic import Field

from instruction_engine import InstructionMiddleware, ReasoningLevel, Settings, ToolGateMiddleware, text_of

from ....compiler.state import FlowState
from ....runtime.models import DECISIONS_API_ROLES, ENGINE_ROLES, ROLE_KINDS
from ....schema import OUTPUTS, Canvas, EngineModels, Loose, Node
from ....templating import base_context, check_syntax, render
from ...base import CONTINUE_NOTE, OPENING_NOTE, TASK_NOTE, FlowNode, GraphPart, output
from .canvas import build_behavior, check_canvas
from .prompt import UserPromptMiddleware


class AgentData(Loose):
    title: str = "Agent"
    name: str = "Assistant"  # how the agent calls itself
    description: str = ""  # personality + general instructions (Jinja)
    prompt: str = ""  # what the model reads as this turn's user message (Jinja); empty = what the user said
    model: str | None = None  # ModelProfile id that writes the replies
    engine_models: EngineModels = Field(default_factory=EngineModels)  # the engine's other models
    reasoning_level: Literal["min", "low", "medium", "high", "max"] = "medium"
    max_steps: int = 10
    progress_messages: Literal["encourage", "discourage", "passthrough"] = "encourage"
    check_replies: bool = False
    check_tool_calls: bool = False
    stream: bool = True  # send the reply token by token (interactive projects only)
    canvas: Canvas = Field(default_factory=Canvas)


def agent_streams(data: AgentData) -> bool:
    """A checked reply is not streamed: the user would see drafts the check rejects."""
    checked = data.check_replies or any(
        n.type == "instruction" and n.data.get("check_reply") for n in data.canvas.nodes)
    return data.stream and not checked


class AgentNode(FlowNode):
    type = "agent"
    ends_turn = "an Agent"
    Data = AgentData

    def compile(self, b, node: Node) -> GraphPart:
        data = AgentData.model_validate(node.data)
        behavior = build_behavior(data.canvas, b.var_types, b.project.id)
        model = b.models.chat(data.model, f"Agent '{data.title or node.id}'")
        interactive = b.project.interactive
        if interactive and agent_streams(data):
            model.tags = ["chat", f"node:{node.id}"]
        engine_llm = b.models.engine_client(data.model, data.engine_models)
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
            enrichment_cache_path=str(b.runtime_dir / "enrichment.json"),
        )
        # Every tool is given to the agent; the gate (outermost) decides which ones the model
        # is offered at each call, then the engine chooses among those.
        stack: list[Any] = [middleware]
        if behavior.tool_gates:
            stack.insert(0, ToolGateMiddleware(behavior.tool_gates, engine_llm, settings=middleware.settings,
                                               agent_description=data.name or "Assistant"))
        stack.append(UserPromptMiddleware())  # innermost: the engine still reads the real message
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
            user_prompt = None
            if data.prompt.strip() and (text := render(data.prompt, base_context(current_vars)).strip()):
                # The message it stands in for: the last thing the user said, else the note above.
                target = next((m for m in reversed(before) if isinstance(m, HumanMessage)), sent[-1])
                user_prompt = {"id": target.id, "text": text}
            result = await agent.ainvoke(
                {
                    "messages": sent,
                    "user_prompt": user_prompt,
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
            changed.update(output(node.id, answer.strip()))
            return {
                "messages": [RemoveMessage(id=i) for i in before_ids - after_ids if i]
                + [m for m in after if m.id not in before_ids],
                "vars": changed,
                "sessions": {node.id: result.get("instruction_session") or {}},
            }

        return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))

    def validate(self, v, node_id: str, data: AgentData) -> None:
        v.check_model(data.model, node_id, "Conversation model")
        for role in ENGINE_ROLES:
            v.check_model(getattr(data.engine_models, role), node_id, f"{role.title()} model",
                          kinds=ROLE_KINDS[role], required=False, decisions_api=role in DECISIONS_API_ROLES)
        if (msg := check_syntax(data.description)):
            v.err(f"Description: {msg}", node_id)
        if (msg := check_syntax(data.prompt)):
            v.err(f"User prompt: {msg}", node_id)
        check_canvas(v, node_id, data.canvas)


NODE = AgentNode()
