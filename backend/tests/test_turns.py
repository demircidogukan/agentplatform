"""Whole conversation turns through Runtime / ConversationService, offline (fake models)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import conversations, storage
from app.conversations import ConversationService
from app.runtime.runner import Runtime
from tests.conftest import edge, node, project, simple_agent_project


async def run_turn(rt: Runtime, p, **kwargs: Any) -> tuple[list[dict], dict]:
    events = [e async for e in rt.turn(p, **{"conversation_id": None, "message": None, **kwargs})]
    done = next((e for e in events if e["type"] in ("done", "error")), None)
    assert done is not None, events
    return events, done


def bank_canvas() -> dict:
    return {"nodes": [
        node("i_block", "instruction", when="the user lost a card", then="Block it with block_card."),
        node("t_block", "tool", name="block_card", kind="mock", description="Blocks a card",
             parameters=[{"name": "last4", "type": "string"}],
             cases=[{"label": "ok", "when": "args.last4 == '4417'", "output": '{"blocked": "{{ args.last4 }}"}',
                     "set_state": [{"variable": "blocked", "action": "set", "input": True}]},
                    {"label": "unknown", "output": '{"error": "no such card"}'}]),
    ], "edges": []}


async def test_agent_turn_with_tool_call_updates_state(fake_models):
    p = storage.save_project(simple_agent_project("turn-tool", canvas=bank_canvas(),
                                                  variables=[{"name": "blocked", "type": "boolean", "default": False}]))
    fake_models.script = [
        AIMessage(content="Let me block it.", tool_calls=[{"name": "block_card", "args": {"last4": "4417"}, "id": "c1"}]),
        "Your card ending 4417 is blocked.",
    ]
    rt = Runtime(InMemorySaver())
    events, done = await run_turn(rt, p, message="I lost my card 4417")

    assert done["type"] == "done", done
    assert [m["text"] for m in done["messages"] if m["role"] == "assistant" and m["kind"] == "reply"] == \
        ["Your card ending 4417 is blocked."]
    assert done["var_changes"]["blocked"] == {"from": False, "to": True}
    assert done["tool_calls"][0]["name"] == "block_card"
    assert '"blocked": "4417"' in done["tool_calls"][0]["result"]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and "node" in kinds and "tool" in kinds
    assert {e["node"] for e in events if e["type"] == "node"} >= {"state", "agent", "response"}
    assert any(e["type"] == "trace" and e.get("event") == "stage" and e.get("stage") == "selection.resolved" for e in events)

    # The conversation continues from the checkpoint.
    fake_models.script = ["Anything else?"]
    _, done2 = await run_turn(rt, p, conversation_id=done["conversation_id"], message="thanks")
    assert done2["type"] == "done" and done2["vars"]["blocked"] is True
    history = await rt.history(p, done["conversation_id"])
    assert [m["role"] for m in history["messages"]][:2] == ["user", "assistant"]


@pytest.mark.parametrize("setting, shown", [
    ({}, ["Let me block it."]),
    ({"progress": "text", "progress_text": "Blocking your card. One moment."}, ["Blocking your card. One moment."]),
    ({"progress": "text", "progress_text": ""}, []),
    ({"progress": "none"}, []),
])
async def test_tool_decides_its_progress_message(fake_models, setting, shown):
    canvas = bank_canvas()
    canvas["nodes"][1]["data"].update(setting)
    p = storage.save_project(simple_agent_project(f"turn-progress-{len(shown)}", canvas=canvas,
                                                  variables=[{"name": "blocked", "type": "boolean", "default": False}]))
    fake_models.script = [
        AIMessage(content="Let me block it.", tool_calls=[{"name": "block_card", "args": {"last4": "4417"}, "id": "c1"}]),
        "Your card ending 4417 is blocked.",
    ]
    events, done = await run_turn(Runtime(InMemorySaver()), p, message="I lost my card 4417")

    assert done["type"] == "done", done
    assert [e["text"] for e in events if e["type"] == "message" and e["kind"] == "progress"] == shown
    assert [m["text"] for m in done["messages"] if m.get("kind") == "progress" and m["text"]] == shown


async def test_greeting_router_replies_and_ask_the_user(fake_models):
    p = storage.save_project(project("turn-flow", [
        node("state", "state", variables=[{"name": "turn", "type": "integer", "default": 0}]),
        node("count", "set_state", updates=[{"variable": "turn", "action": "add", "input": 1}]),
        node("route", "router", mode="rules", routes=[{"id": "first", "expression": "state.turn == 1"}]),
        node("hello", "replies", replies=[{"id": "r1", "text": "Hello! (turn {{ state.turn }})"}]),
        node("ask", "human_input", prompt="Your name?"),
        node("bye", "replies", replies=[{"id": "r2", "text": "Bye {{ state.nodes.ask }}"}]),
        node("response", "response"),
    ], [
        edge("state", "count"), edge("count", "route"),
        edge("route", "hello", "first", "r1"), edge("route", "ask", "else"),
        edge("ask", "bye", target_handle="r2"),
        edge("hello", "response"), edge("bye", "response"),
    ]))
    rt = Runtime(InMemorySaver())
    _, opened = await run_turn(rt, p)  # opening without a message
    assert [m["text"] for m in opened["messages"]] == ["Hello! (turn 1)"]
    assert opened["vars"]["nodes"]["route"] == {"route": "first", "label": "first"}

    cid = opened["conversation_id"]
    _, asked = await run_turn(rt, p, conversation_id=cid, message="hi")
    assert asked["waiting"] == "ask" and asked["messages"][-1]["text"] == "Your name?"
    _, answered = await run_turn(rt, p, conversation_id=cid, message="Ada")
    assert answered["waiting"] is None
    assert answered["messages"][-1]["text"] == "Bye Ada"


async def test_turn_errors(fake_models):
    rt = Runtime(InMemorySaver())
    batch = storage.save_project(simple_agent_project("turn-batch", interactive=False))
    _, err = await run_turn(rt, batch, conversation_id="x", message="hi")
    assert err["type"] == "error" and "not interactive" in err["message"]

    broken = storage.save_project(project("turn-broken", [node("state", "state")], []))
    _, err = await run_turn(rt, broken, message="hi")
    assert err["type"] == "error" and err["issues"]

    ok = storage.save_project(simple_agent_project("turn-unknown"))
    _, err = await run_turn(rt, ok, conversation_id="nope", message="hi")
    assert err["type"] == "error" and "Unknown conversation" in err["message"]


async def test_conversation_service_logs_the_turn(fake_models):
    p = storage.save_project(simple_agent_project("turn-log"))
    fake_models.script = ["Hi there."]
    svc = ConversationService(Runtime(InMemorySaver()))
    out = await svc.run(p, conversation_id=None, message="hello", source="api")
    assert out["request_id"].startswith("req_")
    listed = conversations.list_requests("turn-log")
    assert listed["total"] == 1 and listed["items"][0]["reply"] == "Hi there."
    log = conversations.conversation_log("turn-log", out["conversation_id"])
    assert log["turns"][0]["detail"]["messages"] == ["Hi there."]
    conversations.delete_project_log("turn-log")
    assert conversations.list_requests("turn-log")["total"] == 0
