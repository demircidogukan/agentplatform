from __future__ import annotations

import asyncio
import time
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import Command
from pydantic import Field, create_model

from instruction_engine import events, text_of

from ....compiler.state import FlowState
from ....runtime.models import EMBEDDING
from ....schema import Loose, Node
from ....templating import base_context, check_syntax, evaluate, render_vars
from ...base import FlowNode, GraphPart, model_name, output


class RouteRow(Loose):
    id: str
    label: str = ""
    expression: str = ""  # Jinja boolean (rules mode); the UI compiles condition rows into it
    description: str = ""  # what this route means (llm mode; Jinja over the variables)
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages


class RouterData(Loose):
    title: str = "Router"
    mode: Literal["rules", "llm", "similarity"] = "rules"
    routes: list[RouteRow] = Field(default_factory=list)
    model: str | None = None  # llm mode
    history: int = Field(20, ge=1)  # llm mode: how many recent messages the model sees
    embedding_model: str | None = None  # similarity mode
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode: lowest score that counts


class RouterNode(FlowNode):
    """Decides where to go next with Command(goto=...): one connection dot per route + else."""

    type = "router"
    Data = RouterData

    def compile(self, b, node: Node) -> GraphPart:
        data = RouterData.model_validate(node.data)
        ids = [r.id for r in data.routes]
        labels = {r.id: r.label or r.id for r in data.routes}
        destinations = {h: b.next_of(node.id, h) for h in [*ids, "else"]}
        classifier = decider = embedder = None
        examples = {r.id: [s.strip() for s in r.examples if s.strip()] for r in data.routes}
        if data.mode == "similarity":
            embedder = b.models.embedding_client(data.embedding_model, f"Router '{data.title or node.id}'")
        if data.mode == "llm" and b.models.get(data.model, f"Router '{data.title or node.id}'").decisions_api:
            decider = b.models.decision_client(data.model, f"Router '{data.title or node.id}'")
        elif data.mode == "llm":
            model = b.models.chat(data.model, f"Router '{data.title or node.id}'")
            choices = tuple([*ids, "else"])
            # Only the route id: no free-text reason, so the call stays short and fast.
            schema = create_model(
                f"{node.id}_route",
                route=(Literal[choices], Field(description="The id of the route that fits best")),  # type: ignore[valid-type]
            )
            classifier = model.with_structured_output(schema, method="function_calling")

        def described(r: RouteRow, variables: dict) -> str:
            try:
                text = render_vars(r.description, variables)
            except Exception as exc:
                events.emit("warning", node=node.id, where="router", route=r.id, error=str(exc))
                text = r.description
            return f"{r.label}. {text}".strip()

        async def run(state: FlowState, config: RunnableConfig) -> Command:
            chosen, why = "else", ""
            variables = state.get("vars") or {}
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
                        "route": described(r, variables),
                        "question": "Does the `route` fit where the conversation should go next?"}}
                     for r in data.routes},
                    route_name="router")
                scores = {i: float((answers.get(i) or {}).get("noul", 0.0)) for i in ids}
                best = max(scores, key=scores.get, default=None)
                if best and scores[best] >= 0.5:
                    chosen = best
            elif classifier is not None:
                options = "\n".join(f"- {r.id}: {described(r, variables)}" for r in data.routes)
                prompt = (
                    "Choose where this conversation goes next.\n\n"
                    f"Routes:\n{options}\n- else: none of the above fits\n\n"
                    + "Conversation:\n"
                    + transcript
                )
                started = time.perf_counter()
                result = await classifier.ainvoke([HumanMessage(content=prompt)], config)
                events.emit("model_call", node=node.id, route="router", model=model_name(model),
                            ms=round((time.perf_counter() - started) * 1000))
                chosen = result.route
            else:
                ctx = base_context(state.get("vars") or {})
                for r in data.routes:
                    try:
                        if r.expression.strip() and evaluate(r.expression, ctx):
                            chosen = r.id
                            break
                    except Exception as exc:
                        events.emit("warning", node=node.id, where="router", route=r.id, error=str(exc))
            label = labels.get(chosen, "else")
            events.emit("route", node=node.id, route=chosen, label=label, why=why or None)
            return Command(update={"vars": output(node.id, {"route": chosen, "label": label})},
                           goto=destinations.get(chosen) or END)

        successors = [t for ts in destinations.values() for t in ts]
        # Command decides at run time: no drawn edges are added for it (no exits).
        return GraphPart([(node.id, run, tuple(dict.fromkeys(successors)) or (END,))])

    def validate(self, v, node_id: str, data: RouterData) -> None:
        if data.mode == "llm":
            v.check_model(data.model, node_id, kinds=("decision",), decisions_api=True)
        if data.mode == "similarity":
            v.check_model(data.embedding_model, node_id, "Embedding model", kinds=EMBEDDING)
        ids = [r.id for r in data.routes]
        if len(set(ids)) != len(ids):
            v.err("Two routes share an id", node_id)
        if not data.routes:
            v.warn("No routes: everything goes to 'else'", node_id)
        for r in data.routes:
            if data.mode == "rules" and (msg := check_syntax(r.expression, expression=True)):
                v.err(f"Route '{r.label or r.id}': {msg}", node_id)
            if data.mode == "llm" and not (r.description or r.label):
                v.warn(f"Route '{r.id}' needs a description for the AI to choose it", node_id)
            if data.mode == "llm" and (msg := check_syntax(r.description)):
                v.err(f"Route '{r.label or r.id}': {msg}", node_id)
            if data.mode == "similarity" and not any(s.strip() for s in r.examples):
                v.warn(f"Route '{r.label or r.id}' has no example messages, so it is never chosen", node_id)
        handles = set(ids) | {"else"}
        for e in v.out_edges.get(node_id, []):
            if e.sourceHandle not in handles:
                v.err(f"A connection leaves from an unknown route '{e.sourceHandle}'", node_id)


NODE = RouterNode()
