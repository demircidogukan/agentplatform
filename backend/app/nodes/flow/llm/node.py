from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import Field, create_model

from instruction_engine import events, text_of

from ....compiler.state import FlowState
from ....schema import Loose, Node, VarType
from ....templating import base_context, check_syntax, coerce, render
from ...base import OPENING_NOTE, TASK_NOTE, FlowNode, GraphPart, model_name, output

_PY = {"string": str, "number": float, "integer": int, "boolean": bool, "json": Any}


class OutputField(Loose):
    name: str
    type: VarType = "string"
    description: str = ""
    enum: list[str] | None = None


class LLMData(Loose):
    title: str = "LLM"
    model: str | None = None
    system: str = ""  # Jinja
    prompt: str = ""  # Jinja; empty = what the user said
    include_history: bool = False  # send the conversation before the prompt
    output: Literal["text", "json"] = "text"
    fields: list[OutputField] = Field(default_factory=list)  # output == "json"


class LLMNode(FlowNode):
    type = "llm"
    Data = LLMData

    def compile(self, b, node: Node) -> GraphPart:
        data = LLMData.model_validate(node.data)
        model = b.models.chat(data.model, f"LLM call '{data.title or node.id}'")
        structured = None
        if data.output == "json":
            schema = _schema(f"{node.id}_output", data.fields)
            structured = model.with_structured_output(schema, method="function_calling")
        interactive = b.project.interactive

        async def run(state: FlowState, config: RunnableConfig) -> dict[str, Any]:
            messages = _messages_for(state, data.system, data.prompt, data.include_history, interactive)
            events.emit("status", node=node.id, status="processing", message="Thinking")
            if structured is not None:
                started = time.perf_counter()
                result = await structured.ainvoke(messages, config)
                events.emit("model_call", node=node.id, route="llm_call", model=model_name(model),
                            ms=round((time.perf_counter() - started) * 1000))
                values = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                kinds = {f.name: f.type for f in data.fields}
                values = {k: coerce(v, kinds.get(k, "string")) for k, v in values.items()}
                events.emit("node_output", node=node.id, output=values)
                return {"vars": output(node.id, values)}
            started = time.perf_counter()
            reply = await model.ainvoke(messages, config)
            usage = getattr(reply, "usage_metadata", None) or {}
            events.emit("model_call", node=node.id, route="llm_call", model=model_name(model),
                        ms=round((time.perf_counter() - started) * 1000),
                        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
            text = text_of(reply).strip()
            events.emit("node_output", node=node.id, output=text)
            return {"vars": output(node.id, text)}

        return GraphPart([(node.id, run, None)], [node.id], b.next_of(node.id))

    def validate(self, v, node_id: str, data: LLMData) -> None:
        from ....compiler.validate import IDENT

        v.check_model(data.model, node_id)
        for label, text in (("System", data.system), ("Prompt", data.prompt)):
            if (msg := check_syntax(text)):
                v.err(f"{label}: {msg}", node_id)
        if data.output == "json":
            if not data.fields:
                v.err("JSON output needs at least one field", node_id)
            for f in data.fields:
                if not IDENT.match(f.name or ""):
                    v.err(f"Field name '{f.name}' must be letters, digits and _", node_id)
        if v.nodes[node_id].data.get("send_to_chat") and data.output == "text":
            v.err("An LLM call can no longer answer the user: use an Agent or a fixed reply", node_id)


def _messages_for(state: FlowState, system: str, prompt: str, history: bool, interactive: bool) -> list[AnyMessage]:
    ctx = base_context(state.get("vars") or {})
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
    out.append(HumanMessage(content=text or (OPENING_NOTE if interactive else TASK_NOTE)))
    return out


def _schema(name: str, fields: list[OutputField]):
    spec: dict[str, Any] = {}
    for f in fields:
        typ: Any = Literal[tuple(f.enum)] if f.enum else _PY.get(f.type, str)  # type: ignore[valid-type]
        spec[f.name] = (typ, Field(..., description=f.description or None))
    return create_model(name, **spec)


NODE = LLMNode()
