"""Tool gates: a tool box's "Offered" setting opens and closes it turn by turn (offline)."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import storage
from app.compiler.validate import validate
from app.runtime.runner import Runtime
from tests.conftest import node, simple_agent_project
from tests.test_turns import run_turn


def mock(name: str, gate: dict | None = None, **case) -> dict:
    data = {"name": name, "kind": "mock", "description": name, "cases": [{"label": "ok", "output": '{"ok": true}', **case}]}
    if gate:
        data["gate"] = gate
    return node(f"t_{name}", "tool", **data)


def gate_stages(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] == "trace" and e.get("stage") == "tools.gate"]


def gated_project(pid: str):
    return simple_agent_project(pid, variables=[{"name": "vip", "type": "boolean", "default": False}], canvas={"nodes": [
        mock("check_vip", set_state=[{"variable": "vip", "action": "set", "input": True}]),
        mock("vip_offer", {"mode": "expression", "expression": "state.vip == true"}),
        mock("refund", {"mode": "ai", "condition": "the user asks for a refund"}),
        mock("greet", {"mode": "similarity", "examples": ["hello there"], "threshold": 0.999}),
        mock("wave", {"mode": "similarity", "examples": ["I want the vip offer"], "threshold": 0.999}),
    ], "edges": []})


async def test_gates_open_and_close_tools_within_a_turn(fake_models):
    p = storage.save_project(gated_project("gate-turn"))
    fake_models.script = [
        AIMessage(content="", tool_calls=[{"name": "vip_offer", "args": {}, "id": "c1"}]),  # closed: refused
        AIMessage(content="", tool_calls=[{"name": "check_vip", "args": {}, "id": "c2"}]),  # opens vip_offer
        "Here is your VIP offer.",
    ]
    events, done = await run_turn(Runtime(InMemorySaver()), p, message="I want the vip offer")
    assert done["type"] == "done", done

    steps = gate_stages(events)
    assert len(steps) == 3
    first, last = steps[0], steps[-1]
    # always-on + AI said yes (fake) + the similarity example that equals the message
    assert set(first["open"]) == {"check_vip", "refund", "wave"}
    assert set(first["closed"]) == {"vip_offer", "greet"}
    assert "vip_offer" in last["open"]  # the variable changed after check_vip ran

    refused = next(c for c in done["tool_calls"] if c["name"] == "vip_offer")
    assert "not available right now" in refused["result"]
    assert done["vars"]["vip"] is True


def test_tools_only_in_a_section_follow_the_section():
    from langchain_core.messages import HumanMessage

    from instruction_engine import Instruction, InstructionMiddleware, ModelRoutes
    from instruction_engine.definitions import Evaluation
    from instruction_engine.selection import TurnContext
    from tests.conftest import FakeLLMClient

    mw = InstructionMiddleware(llm=FakeLLMClient(ModelRoutes()), instructions=[
        Instruction(id="lost", when="the user lost a card", then="Block it.", tools=["block_card"]),
        Instruction(id="limits", when="the user asks about limits", then="Show them.", tools=["get_limits"]),
    ])
    ctx = TurnContext(messages=[HumanMessage("I lost my card")], session={})
    ctx.matched = [Evaluation(mw.selector.instructions["lost"], True, 1.0, "", "llm")]

    mw.selector.select_tools(ctx, ["list_cards", "block_card", "get_limits"])
    assert ctx.available_tools == ["list_cards", "block_card"]  # unlinked stays, order kept

    ctx.blocked = {"lost"}
    mw.selector.select_tools(ctx, ["list_cards", "block_card", "get_limits"])
    assert ctx.available_tools == ["list_cards"]


def test_section_mode_uses_connections_and_own_checks_ignore_them():
    from app.nodes.flow.agent.canvas import build_behavior
    from app.schema import Canvas
    from tests.conftest import edge

    canvas = Canvas.model_validate({"nodes": [
        node("i_lost", "instruction", when="the user lost a card", then="Block it."),
        mock("old_style"),  # "always" + a connection: an older project, counts as section
        mock("in_section", {"mode": "section"}),
        mock("own_check", {"mode": "ai", "condition": "the user is angry"}),
    ], "edges": [edge("i_lost", "t_old_style"), edge("i_lost", "t_in_section"), edge("i_lost", "t_own_check")]})
    b = build_behavior(canvas, {})
    assert b.instructions[0].tools == ["old_style", "in_section"]
    assert [g.tool for g in b.tool_gates] == ["own_check"]

    p = simple_agent_project("gate-sections", canvas={"nodes": [*canvas.model_dump()["nodes"], mock("empty", {"mode": "section"})],
                                                      "edges": canvas.model_dump()["edges"]})
    issues = {(i.agent_node, i.level) for i in validate(p) if "section" in i.message}
    assert issues == {("t_empty", "error"), ("t_own_check", "warning")}


async def test_agent_without_gates_has_no_gate_middleware(fake_models):
    p = storage.save_project(simple_agent_project("gate-none", canvas={"nodes": [mock("check_vip")], "edges": []}))
    fake_models.script = ["Hi."]
    events, done = await run_turn(Runtime(InMemorySaver()), p, message="hello")
    assert done["type"] == "done" and gate_stages(events) == []


def test_gate_settings_are_validated():
    p = simple_agent_project("gate-bad", canvas={"nodes": [
        mock("a", {"mode": "expression", "expression": "state.x =="}),
        mock("b", {"mode": "ai", "condition": " "}),
        mock("c", {"mode": "similarity", "examples": []}),
    ], "edges": []})
    messages = {(i.agent_node, i.message.split(":")[0]) for i in validate(p) if i.level == "error"}
    assert {("t_a", "Offered when"), ("t_b", "Offered when"), ("t_c", "Offered when")} <= messages
