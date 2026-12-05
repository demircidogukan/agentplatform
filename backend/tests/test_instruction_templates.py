"""Instruction texts (section title / when / then, AI conditions, router descriptions) are Jinja."""

from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import storage
from app.compiler.validate import validate
from app.runtime.runner import Runtime
from app.templating import render_vars
from instruction_engine import Instruction
from instruction_engine.definitions import filled_with
from tests.conftest import node, simple_agent_project
from tests.test_turns import run_turn


def test_instruction_text_is_rendered_only_inside_a_turn():
    ins = Instruction(id="i", title="{{ state.tier }} customers", when="the {{ state.tier }} user asks",
                      then="Offer {{ state.tier | upper }} perks")
    assert "{{ state.tier }}" in ins.render()  # outside a turn: the template (stable for caches)
    with filled_with(render_vars, {"tier": "gold"}):
        assert ins.render() == "# gold customers\n\nWhen: the gold user asks\n\nOffer GOLD perks"
        assert ins.one_line() == "WHEN the gold user asks THEN Offer GOLD perks"
    with filled_with(render_vars, {}):
        assert Instruction(id="b", then="{{ broken").render() == "{{ broken"  # kept as written


def _system_text(call: list) -> str:
    system = next(m for m in call if isinstance(m, SystemMessage))
    content = system.content
    return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content)


async def test_agent_prompt_shows_sections_with_the_variables(fake_models):
    p = simple_agent_project("tpl-agent", variables=[{"name": "tier", "type": "string", "default": "gold"}], canvas={
        "nodes": [node("i1", "instruction", title="Perks", then="The customer is {{ state.tier }}: offer {{ state.tier }} perks.",
                       importance="low")],
        "edges": []})
    p = storage.save_project(p)
    _, done = await run_turn(Runtime(InMemorySaver()), p, message="hi")
    assert done["type"] == "done", done
    text = _system_text(fake_models.calls[-1])
    assert "The customer is gold: offer gold perks." in text
    assert "{{" not in text


def test_bad_templates_in_ai_text_are_errors(fake_models):
    p = simple_agent_project("tpl-bad", canvas={"nodes": [
        node("i1", "instruction", when="the user is {{ state.x", then="ok"),
        node("c1", "condition", mode="ai", condition="{% if %}"),
        node("t1", "tool", name="t", kind="mock", description="t", gate={"mode": "ai", "condition": "{{ }"}),
    ], "edges": [{"id": "e1", "source": "c1", "target": "i1"}]})
    issues = validate(p)
    bad = {i.agent_node for i in issues if i.level == "error"}
    assert {"i1", "c1", "t1"} <= bad, issues
