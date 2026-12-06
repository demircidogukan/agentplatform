"""Prompt preview: what one Agent box would send its model for a message and variables.

Built by the same engine code a turn uses, from the project as given (saved or not), but
no model is ever called. Checks made in code run as in a turn (variables, words mentioned).
Checks a model would make (AI decides, similarity) hold only when the caller says so.
Nothing is replied, run or kept.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from instruction_engine import InstructionMiddleware, LLMClient, ModelRoutes, Settings

from .nodes.canvas.condition.node import mentions
from .nodes.flow.agent.canvas import build_behavior
from .nodes.flow.agent.node import AgentData
from .nodes.flow.state.node import StateData
from .runtime.runner import _starting_values
from .schema import USER_MESSAGE, Project
from .templating import base_context, coerce, render, render_vars


class PreviewRequest(BaseModel):
    project: Project | None = None  # the unsaved document; the saved one when left out
    message: str = ""
    state: dict[str, Any] = Field(default_factory=dict)  # variables, over their starting values
    assume: dict[str, bool] = Field(default_factory=dict)  # box id -> its check holds / doesn't


async def preview_prompt(project: Project, agent_id: str, body: PreviewRequest) -> dict[str, Any]:
    node = next((n for n in project.flow.nodes if n.id == agent_id and n.type == "agent"), None)
    if node is None:
        raise ValueError("This project has no such Agent box")
    data = AgentData.model_validate(node.data)

    entry = next((n for n in project.flow.nodes if n.type == "state"), None)
    declared = StateData.model_validate(entry.data).variables if entry else []
    types = {v.name: v.type for v in declared}
    variables = {**_starting_values(project), USER_MESSAGE: body.message}
    variables.update({k: coerce(v, types[k]) if k in types else v for k, v in body.state.items()})

    behavior = build_behavior(data.canvas, types, project.id)

    def describe(ctx: Any) -> str:
        return render(data.description, base_context(ctx.vars))

    settings = Settings(max_steps=data.max_steps,
                        progress_mode=data.progress_messages if project.interactive else "discourage")
    engine = InstructionMiddleware(instructions=behavior.instructions, links=behavior.links,
                                   agent_name=data.name or "Assistant", agent_description=describe,
                                   settings=settings, llm=LLMClient(ModelRoutes()),  # never called, see below
                                   text_renderer=render_vars)

    # Every check that would ask a model has its answer up front: "no", unless the caller says.
    by_model = [i for i in behavior.instructions if i.similar is not None or (i.when and i.predicate is None)]
    assume = {**{i.id: False for i in by_model}, **body.assume}

    messages = [HumanMessage(content=body.message, id="now")] if body.message.strip() else []
    state: dict[str, Any] = {"messages": messages, "vars": variables}

    # A tool's own "Offered" check: variables are checked here; an AI or similarity one
    # needs a model, so the tool is reported apart instead of being guessed.
    gates = {g.tool: g for g in behavior.tool_gates}
    undecided = [n for n, g in gates.items() if g.mode != "predicate"]
    closed = {n for n, g in gates.items() if g.mode == "predicate" and g.predicate and not g.predicate(variables)}
    tools = [t for t in behavior.tools if t.name not in closed and t.name not in undecided]

    out = await engine.preview(state, tools, assume)
    out["tools_decided_by_model"] = undecided

    # Which word each "Word mentioned" condition found, by box id.
    out["matched"] = {b.id: word for b in data.canvas.nodes
                      if b.type == "condition" and b.data.get("mode") == "mention"
                      and (word := mentions(body.message, [w for w in b.data.get("words") or [] if w.strip()]))}

    prompt = render(data.prompt, base_context(variables)).strip() if data.prompt.strip() else ""
    out["user_message"] = prompt or body.message  # what the reply model reads as this turn's message
    return out
