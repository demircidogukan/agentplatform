"""An Agent box's own canvas → instruction-engine inputs.

Boxes:     instruction, condition, tool, knowledge, glossary, context_value
Edges (meaning from the box types, like the old studio):
  instruction — tool          the instruction uses the tool
  instruction — knowledge     the instruction uses the knowledge search (tool mode)
  condition  → instruction    the instruction applies only while the condition holds
  condition  → condition      the lower condition is checked only while the upper holds
  instruction → instruction   edge.data.kind: triggers | requires | blocks | overrides
                              (default requires: the lower one applies only after the upper)
A condition box in "expression" mode is evaluated in code over the variables (no
model call); in "ai" mode the engine asks a model whether the situation holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

from instruction_engine import ContextValue, GlossaryTerm, Importance, Instruction, Link
from instruction_engine.definitions import Similarity

from ..schema import (
    AGENT_NODE_TYPES,
    LINK_KINDS,
    Canvas,
    ConditionData,
    ContextValueData,
    GlossaryData,
    InstructionData,
    KnowledgeData,
    ToolData,
)
from ..templating import base_context, evaluate, render
from .tools import build_tool, knowledge_tool, search_knowledge

_IMPORTANCE = {"low": Importance.LOW, "normal": Importance.NORMAL, "high": Importance.HIGH}
RULE_TYPES = {"instruction", "condition"}
TOOL_TYPES = {"tool", "knowledge"}


@dataclass
class AgentBehavior:
    instructions: list[Instruction] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    terms: list[GlossaryTerm] = field(default_factory=list)
    context_values: list[ContextValue] = field(default_factory=list)
    tools: list[BaseTool] = field(default_factory=list)
    consequential: list[str] = field(default_factory=list)
    # node id → what the engine calls it (instructions use the node id)
    node_of_tool: dict[str, str] = field(default_factory=dict)


def edge_meaning(a: str, b: str) -> str | None:
    if a in RULE_TYPES and b in RULE_TYPES:
        return "only_when" if "condition" in (a, b) and {a, b} != {"condition"} else "link"
    if (a in RULE_TYPES and b in TOOL_TYPES) or (b in RULE_TYPES and a in TOOL_TYPES):
        return "uses"
    return None


def _predicate(expression: str):
    def check(ctx: Any) -> bool:
        return bool(evaluate(expression, base_context(ctx.vars)))

    return check


def _context_value(cv: ContextValueData) -> ContextValue:
    def value(ctx: Any) -> str:
        return render(cv.value, base_context(ctx.vars))

    return ContextValue(name=cv.name, value=value, description=cv.description or None)


def _knowledge_value(project_id: str, d: KnowledgeData) -> ContextValue:
    async def value(ctx: Any) -> Any:
        if d.query.strip():
            query = render(d.query, base_context(ctx.vars)).strip()
        else:  # nothing written: search for what the user said
            said = ctx.user_messages()
            query = said[-1][0].removeprefix("user: ").strip() if said else ""
        if not query:
            return []
        try:
            found = await search_knowledge(project_id, d, query, ctx.vars)
        except Exception as exc:
            return {"error": f"Knowledge search failed: {exc}"[:300]}
        return [{"question": r["question"], "answer": r["answer"]} for r in found] or "nothing relevant found"

    return ContextValue(name=d.title or d.name or "knowledge", value=value,
                        description="answers found in the knowledge base for this message; use them when relevant")


def build_behavior(canvas: Canvas, var_types: dict[str, str], project_id: str = "") -> AgentBehavior:
    out = AgentBehavior()
    nodes = {n.id: n for n in canvas.nodes if n.type in AGENT_NODE_TYPES}
    by_id: dict[str, Instruction] = {}
    tools_by_node: dict[str, Any] = {}  # node id → ToolData / KnowledgeData offered as a tool

    for n in nodes.values():
        if n.type == "instruction":
            d = InstructionData.model_validate(n.data)
            if not (d.when.strip() or d.then.strip()):
                continue
            by_id[n.id] = Instruction(
                id=n.id, title=d.title or None, when=d.when.strip() or None, then=d.then.strip() or None,
                importance=_IMPORTANCE[d.importance], priority=d.priority,
                check_reply=d.check_reply, check_tool_calls=d.check_tool_calls,
                trigger_examples=[s for s in d.trigger_examples if s.strip()],
                non_trigger_examples=[s for s in d.non_trigger_examples if s.strip()],
            )
        elif n.type == "condition":
            d = ConditionData.model_validate(n.data)
            if d.mode == "expression":
                by_id[n.id] = Instruction(id=n.id, title=d.title or None, when=d.title or d.expression,
                                          predicate=_predicate(d.expression or "true"))
            elif d.mode == "similarity":
                examples = tuple(s.strip() for s in d.examples if s.strip())
                if examples:
                    by_id[n.id] = Instruction(id=n.id, title=d.title or None,
                                              when=d.title or f"the user says something like: {examples[0]}",
                                              similar=Similarity(examples, d.threshold))
            elif d.condition.strip():
                by_id[n.id] = Instruction(id=n.id, title=d.title or None, when=d.condition.strip())
        elif n.type == "tool":
            d = ToolData.model_validate(n.data)
            tools_by_node[n.id] = d
            out.tools.append(build_tool(d, var_types))
            out.node_of_tool[d.name] = n.id
            if d.consequential:
                out.consequential.append(d.name)
        elif n.type == "knowledge":
            d = KnowledgeData.model_validate(n.data)
            if not d.kb_id:
                continue
            if d.mode == "auto":
                out.context_values.append(_knowledge_value(project_id, d))
            else:
                tools_by_node[n.id] = d
                out.tools.append(knowledge_tool(project_id, d))
                out.node_of_tool[d.name] = n.id
        elif n.type == "glossary":
            d = GlossaryData.model_validate(n.data)
            for i, t in enumerate(d.terms):
                if not t.name.strip():
                    continue
                syn = t.synonyms if isinstance(t.synonyms, list) else [s.strip() for s in t.synonyms.split(",")]
                out.terms.append(GlossaryTerm(id=f"{n.id}:{i}", name=t.name.strip(), description=t.description,
                                              synonyms=[s for s in syn if s]))
        elif n.type == "context_value":
            d = ContextValueData.model_validate(n.data)
            if d.name.strip():
                out.context_values.append(_context_value(d))

    for e in canvas.edges:
        a, b = nodes.get(e.source), nodes.get(e.target)
        if a is None or b is None:
            continue
        meaning = edge_meaning(a.type, b.type)
        if meaning == "uses":
            rule, tool = (a, b) if a.type in RULE_TYPES else (b, a)
            if rule.id in by_id and tool.id in tools_by_node:
                by_id[rule.id].tools.append(tools_by_node[tool.id].name)
        elif meaning == "only_when":
            cond, rule = (a, b) if a.type == "condition" else (b, a)
            if cond.id in by_id and rule.id in by_id:
                out.links.append(Link("requires", source=rule.id, target=cond.id))
        elif meaning == "link" and e.source in by_id and e.target in by_id:
            if a.type == "condition" and b.type == "condition":
                out.links.append(Link("requires", source=e.target, target=e.source))
                continue
            kind = (e.data or {}).get("kind") or "requires"
            if kind not in LINK_KINDS:
                continue
            if kind == "requires":  # drawn upper → lower: the lower one requires the upper
                out.links.append(Link("requires", source=e.target, target=e.source))
            else:
                out.links.append(Link(kind, source=e.source, target=e.target))  # type: ignore[arg-type]

    # Expression conditions change when tools write variables: check them again then.
    writers = [d.name for d in tools_by_node.values() if isinstance(d, ToolData)
               and (d.set_state or any(c.set_state for c in d.cases))]
    for ins in by_id.values():
        if ins.predicate is not None:
            ins.recheck_after_tools = list(writers)

    out.instructions = list(by_id.values())
    return out
