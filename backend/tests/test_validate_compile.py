"""compiler/validate.py, nodes/flow/agent/canvas.py and the graph FlowBuilder produces."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.nodes.flow.agent.canvas import build_behavior, edge_meaning
from app.compiler.build import ROW, WAIT, CompileError, compile_project
from app.compiler.validate import validate
from app.runtime.models import Models
from app.schema import Canvas, EngineModels, ModelProfile
from tests.conftest import ENGINE_MODELS, edge, node, project, simple_agent_project

MODELS = Models([ModelProfile(id="m", model="test/model"),
                 ModelProfile(id="e", kind="embedding", model="test/embed"),
                 ModelProfile(id="jev", kind="decision", model="~typesafe/jev-latest")],
                {"m": "k", "e": "k", "jev": "k"})


def errors(p, models=MODELS) -> list[str]:
    return [i.message for i in validate(p, models) if i.level == "error"]


def test_minimal_project_is_valid():
    assert errors(simple_agent_project("ok")) == []


def test_missing_state_and_response():
    p = project("bad", [node("agent", "agent", model="m")], [])
    msgs = errors(p)
    assert any("exactly one State box" in m for m in msgs)
    assert any("needs a Response block" in m for m in msgs)


def test_agent_must_end_at_response_in_interactive_projects():
    p = project("bad2", [node("state", "state"), node("agent", "agent", model="m"),
                         node("llm", "llm", model="m", prompt="x"), node("response", "response")],
                [edge("state", "agent"), edge("agent", "llm"), edge("llm", "response")])
    assert any("Nothing can run after an Agent" in m for m in errors(p))


def test_replies_end_the_turn_and_speaking_boxes_need_an_interactive_project():
    # The box classes' `ends_turn` / `speaks` drive these rules, not their type names.
    nodes = [node("state", "state"), node("ask", "human_input"),
             node("rep", "replies", replies=[{"id": "r1", "label": "Hi", "text": "Hi"}]),
             node("llm", "llm", model="m", prompt="x"), node("response", "response")]
    edges = [edge("state", "ask"), edge("ask", "rep", target_handle="r1"), edge("rep", "llm"), edge("llm", "response")]
    msgs = errors(project("talk", nodes, edges))
    assert any("Nothing can run after Replies" in m for m in msgs)
    msgs = errors(project("talk2", nodes, edges, interactive=False))
    assert any("'Ask the user' talks to a user" in m for m in msgs)
    assert any("'Replies' talks to a user" in m for m in msgs)
    assert not any("Nothing can run after" in m for m in msgs)


def test_unknown_and_missing_models():
    p = simple_agent_project("nomodel")
    p.flow.nodes[1].data["model"] = "gone"
    assert any("was removed" in m for m in errors(p))
    p.flow.nodes[1].data["model"] = None
    assert any("pick a model" in m for m in errors(p))


def test_every_engine_role_needs_a_listed_model():
    p = simple_agent_project("roles")
    del p.flow.nodes[1].data["engine_models"]["summarizer"]
    assert any(m.startswith("Summarizer model: pick a model") for m in errors(p))
    with pytest.raises(CompileError, match="Summarizer model"):
        compile_project(p, MODELS, Path(tempfile.mkdtemp()))


def test_engine_client_uses_only_listed_models():
    picks = EngineModels(**{**ENGINE_MODELS, "relevance": "jev"})
    routes = MODELS.engine_client("m", picks).routes
    used = {routes.batch_relevance} | {getattr(routes, r).model for r in
                                        ("reply", "relevance", "summarizer", "enrichment", "progress", "embedding")}
    assert used == {p.model for p in MODELS.profiles.values()}


def test_variable_names_and_templates():
    p = simple_agent_project("vars", variables=[{"name": "nodes"}, {"name": "x y"}])
    p.flow.nodes[1].data["description"] = "{{ broken"
    msgs = errors(p)
    assert any("'nodes' is taken" in m for m in msgs)
    assert any("must be letters" in m for m in msgs)
    assert any(m.startswith("Description:") for m in msgs)


def test_tool_issues_inside_agent_canvas():
    canvas = {"nodes": [node("t1", "tool", name="get it", kind="mock", cases=[]),
                        node("t2", "tool", name="py", kind="python", code="print(1)")], "edges": []}
    issues = validate(simple_agent_project("tools", canvas=canvas), MODELS)
    by_box = {(i.agent_node, i.message) for i in issues if i.level == "error"}
    assert ("t1", "Tool name must be letters, digits and _") in by_box
    assert ("t1", "A mock tool needs at least one response") in by_box
    assert ("t2", "The code must define run(args, state)") in by_box


def test_non_interactive_project_rejects_replies():
    p = project("batch", [node("state", "state"), node("r", "replies", replies=[{"id": "a", "text": "hi"}]),
                          node("response", "response")],
                [edge("state", "r", target_handle="a"), edge("r", "response")], interactive=False)
    assert any("not interactive" in m for m in errors(p))


def test_edge_meaning():
    # "Offered in sections" is stored as these edges (and old projects have them).
    assert edge_meaning("instruction", "tool") == "uses"
    assert edge_meaning("tool", "condition") == "uses"
    assert edge_meaning("condition", "instruction") == "only_when"
    assert edge_meaning("instruction", "instruction") == "link"
    assert edge_meaning("condition", "condition") == "link"
    assert edge_meaning("glossary", "tool") is None


def test_build_behavior_links_tools_and_conditions():
    canvas = Canvas.model_validate({"nodes": [
        node("i1", "instruction", when="user is angry", then="apologize", importance="high"),
        node("i2", "instruction", when="", then="offer a refund"),
        node("i3", "instruction", when="", then=""),  # empty: ignored
        node("c1", "condition", mode="expression", expression="state.vip"),
        node("t1", "tool", name="refund", kind="mock",
             cases=[{"output": "{}", "set_state": [{"variable": "vip", "action": "set", "input": True}]}]),
        node("g", "glossary", terms=[{"name": "FAST", "description": "instant transfer", "synonyms": "fast, hızlı"}]),
        node("cv", "context_value", name="tier", value="{{ state.tier }}"),
    ], "edges": [
        edge("i1", "i2", kind="triggers"),
        edge("c1", "i2"),
        edge("i2", "t1"),
    ]})
    b = build_behavior(canvas, {"vip": "boolean"})
    ids = {i.id for i in b.instructions}
    assert ids == {"i1", "i2", "c1"}
    assert {(link.kind, link.source, link.target) for link in b.links} == {("triggers", "i1", "i2"), ("requires", "i2", "c1")}
    by_id = {i.id: i for i in b.instructions}
    assert by_id["i2"].tools == ["refund"]  # gate "always" + a connection = in sections
    assert by_id["c1"].recheck_after_tools == ["refund"]  # the tool writes a variable
    assert b.terms[0].synonyms == ["fast", "hızlı"]
    assert [t.name for t in b.tools] == ["refund"]
    assert b.context_values[0].name == "tier"


def test_compile_error_lists_issues():
    with pytest.raises(CompileError) as exc:
        compile_project(project("e", [], []), MODELS, None)  # type: ignore[arg-type]
    assert exc.value.issues


def test_graph_shape(tmp_path):
    p = project("shape", [
        node("state", "state", variables=[{"name": "turn", "type": "integer", "default": 0}]),
        node("count", "set_state", updates=[{"variable": "turn", "action": "add", "input": 1}]),
        node("route", "router", mode="rules", routes=[{"id": "first", "expression": "state.turn == 1"}]),
        node("hello", "replies", replies=[{"id": "r1", "text": "Hello!"}]),
        node("ask", "human_input", prompt="Your name?"),
        node("bye", "replies", replies=[{"id": "r2", "text": "Bye {{ state.nodes.ask }}"}]),
        node("response", "response"),
    ], [
        edge("state", "count"), edge("count", "route"),
        edge("route", "hello", "first", "r1"), edge("route", "ask", "else"),
        edge("ask", "bye", target_handle="r2"),
        edge("hello", "response"), edge("bye", "response"),
    ])
    assert errors(p) == []
    graph = compile_project(p, MODELS, tmp_path)
    names = set(graph.get_graph().nodes)
    assert {"state", "count", "route", "ask", "ask" + WAIT, "response",
            f"hello{ROW}r1", f"bye{ROW}r2"} <= names


def test_tool_with_its_own_gate_ignores_its_sections():
    canvas = Canvas.model_validate({"nodes": [
        node("i", "instruction", when="", then="offer a refund"),
        node("t", "tool", name="refund", kind="mock", gate={"mode": "expression", "expression": "state.vip"}),
    ], "edges": [edge("i", "t")]})
    b = build_behavior(canvas, {"vip": "boolean"})
    assert b.instructions[0].tools == []
    assert [g.tool for g in b.tool_gates] == ["refund"]


def test_projects_saved_with_the_removed_checks_still_load():
    # "Check replies / tool calls" were removed: old settings are kept as unknown keys and ignored.
    p = simple_agent_project("oldchecks")
    p.flow.nodes[1].data.update(check_replies=True, check_tool_calls=True)
    p.flow.nodes[1].data["engine_models"]["checker"] = "gone"
    assert errors(p) == []
    compile_project(p, MODELS, Path(tempfile.mkdtemp()))
