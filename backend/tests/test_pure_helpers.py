"""Pure helpers: runner event translation, test-scenario checks, knowledge file parsing, tool contracts."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessageChunk

from app import knowledge, tool_spec
from app.runtime.runner import Runtime
from app.testing import _check, clean_scenario
from tests.conftest import node, simple_agent_project


# ── runner._translate ────────────────────────────────────────────────────────

def translate(ns, mode, chunk, started=None, calls=None):
    return Runtime._translate(ns, mode, chunk, started if started is not None else {}, calls if calls is not None else {})


def test_translate_tasks_into_node_events():
    started: dict = {}
    assert translate((), "tasks", {"id": "1", "name": "agent", "input": {}}, started) == \
        [{"type": "node", "node": "agent", "status": "start"}]
    [end] = translate((), "tasks", {"id": "1", "name": "agent", "result": {}}, started)
    assert end["status"] == "end" and end["ms"] is not None
    assert translate((), "tasks", {"id": "2", "name": "r__row__a", "input": {}})[0]["node"] == "r"
    assert translate((), "tasks", {"id": "3", "name": "ask__wait", "interrupts": [1]})[0]["status"] == "waiting"
    assert translate((), "tasks", {"id": "4", "name": "x", "error": "boom"})[0]["status"] == "error"
    assert translate(("agent:1",), "tasks", {"id": "5", "name": "model"}) == []  # inside an agent
    assert translate((), "tasks", {"id": "6", "name": "__start__", "input": {}}) == []


def test_translate_tokens_only_from_tagged_chat_models():
    chunk = AIMessageChunk(content="Hel", id="m1")
    assert translate(("agent:1",), "messages", (chunk, {"tags": ["chat", "node:agent"]})) == \
        [{"type": "token", "node": "agent", "id": "m1", "text": "Hel"}]
    assert translate(("agent:1",), "messages", (chunk, {"tags": []})) == []


def test_translate_custom_events():
    calls: dict = {}
    [call] = translate(("agent:1",), "custom", {"event": "tool_call", "name": "t", "id": "c1", "args": {"a": 1}}, calls=calls)
    assert call == {"type": "tool", "phase": "call", "node": "agent", "name": "t", "id": "c1", "args": {"a": 1}}
    [res] = translate(("agent:1",), "custom", {"event": "tool_result", "name": "t", "id": "c1", "content": "ok", "ms": 3}, calls=calls)
    assert res["phase"] == "result" and calls["c1"]["result"] == "ok"
    assert translate((), "custom", {"event": "message", "node": "r", "text": "hi"}) == \
        [{"type": "message", "node": "r", "kind": "reply", "text": "hi"}]
    assert translate(("a:1",), "custom", {"event": "progress_message", "text": "wait"})[0]["kind"] == "progress"
    [trace] = translate(("a:1",), "custom", {"event": "stage", "stage": "x"})
    assert trace == {"type": "trace", "node": "a", "event": "stage", "stage": "x"}


# ── testing._check / clean_scenario ──────────────────────────────────────────

@pytest.mark.parametrize("op,actual,want,ok", [
    ("equals", "Paid", "paid", True),
    ("equals", 3, "3.0", True),
    ("equals", True, "yes", True),
    ("not_equals", "a", "b", True),
    ("contains", {"x": "hello"}, "hell", True),
    ("greater_than", 5, "4", True),
    ("less_than", "x", "4", False),
    ("is_empty", "", "", True),
    ("not_empty", 0, "", True),
])
def test_scenario_checks(op, actual, want, ok):
    assert _check({"variable": "v", "op": op, "value": want}, {"v": actual})["pass"] is ok


def test_clean_scenario_defaults_and_limits():
    s = clean_scenario({"mode": "weird", "max_turns": 99, "script": ["a", " "], "checks": [{"variable": "", "op": "x"}]})
    assert s["mode"] == "simulated" and s["max_turns"] == 40 and s["script"] == ["a"] and s["checks"] == []
    assert s["id"].startswith("sc_")


# ── knowledge.parse_file / build_filter ──────────────────────────────────────

def test_parse_json_and_csv():
    recs = knowledge.parse_file("a.json", '{"records": [{"id": "1", "question": "q", "answer": "a", "cat": "card"}]}')
    assert recs == [{"id": "1", "question": "q", "answer": "a", "fields": {"cat": "card"}}]
    recs = knowledge.parse_file("a.csv", "﻿question;answer;n;vip\nq1;a1;3;true\n")
    assert recs[0]["fields"] == {"n": 3, "vip": True}


@pytest.mark.parametrize("name,content,msg", [
    ("a.txt", "", "Only .json or .csv"),
    ("a.json", "[{\"question\": \"q\"}]", "'question' and 'answer' are required"),
    ("a.json", "[{\"question\": \"q\", \"answer\": \"a\", \"bad name\": 1}]", "invalid field name"),
    ("a.json", "[]", "no records"),
    ("a.json", "{", "Could not read JSON"),
])
def test_parse_errors(name, content, msg):
    with pytest.raises(knowledge.KnowledgeError, match=msg):
        knowledge.parse_file(name, content)


def test_build_filter():
    f = knowledge.build_filter([{"field": "n", "op": "gte", "value": "2"}, {"field": "c", "op": "in", "value": "a, b"},
                                {"field": "skip", "op": "eq", "value": ""}], {"c": {"type": "text"}})
    assert len(f.must) == 2 and f.must_not is None
    assert knowledge.build_filter([], {}) is None


# ── tool_spec ────────────────────────────────────────────────────────────────

def test_tool_contract_from_mock_tool():
    canvas = {"nodes": [node("t", "tool", name="get_balance", kind="mock", description="Balance",
                             parameters=[{"name": "account", "type": "string"}],
                             cases=[{"label": "found", "when": "args.account == '1'", "output": '{"balance": 10}',
                                     "set_state": [{"variable": "seen", "action": "set", "input": True}]},
                                    {"label": "missing", "output": '{"error": "no account"}'}])], "edges": []}
    p = simple_agent_project("spec", canvas=canvas, variables=[{"name": "seen", "type": "boolean"}]).model_dump(mode="json")
    [tool] = tool_spec.analyze(p)
    assert tool["name"] == "get_balance"
    doc = tool_spec.openapi(p)
    assert "/tools/get_balance" in doc["paths"]
    assert "get_balance" in tool_spec.markdown(p)


def test_diagnosis_prompt_names_every_box_type():
    # The test-failure diagnosis is told what a project looks like; keep its box lists current.
    import re

    from app.nodes import CANVAS_BOXES, FLOW_NODES
    from app.testing import DIAGNOSIS_PROMPT

    flow_list = re.search(r"run for every user message \(([^)]*)\)", DIAGNOSIS_PROMPT).group(1)
    assert sorted(t.strip() for t in flow_list.split(",")) == sorted(FLOW_NODES)
    for box in CANVAS_BOXES:
        assert box in DIAGNOSIS_PROMPT
