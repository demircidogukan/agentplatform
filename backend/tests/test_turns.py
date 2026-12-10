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
    ({}, []),  # what the model writes next to a tool call is never shown
    ({"progress_text": "Blocking your card. One moment."}, ["Blocking your card. One moment."]),
    ({"progress_text": ""}, []),
    ({"progress": "none", "progress_text": "Old text"}, []),  # saved before the change: mode "none" wins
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
    detail = log["turns"][0]["detail"]
    assert detail["messages"] == ["Hi there."]
    # The timed events a trace is rebuilt from: every event but start/done, in order.
    timeline = detail["timeline"]
    kinds = {e["type"] for e in timeline}
    assert {"node", "message"} <= kinds and not kinds & {"start", "done"}
    assert all(isinstance(e["at"], int) for e in timeline)
    assert [e["at"] for e in timeline] == sorted(e["at"] for e in timeline)
    assert sum(e["type"] == "token" for e in timeline) <= len({e.get("id") for e in timeline if e["type"] == "token"})
    conversations.delete_project_log("turn-log")
    assert conversations.list_requests("turn-log")["total"] == 0


async def test_history_summary_is_one_message_first_in_the_shared_history(fake_models, monkeypatch):
    """LangChain's SummarizationMiddleware shortens the history; the summary is a message the
    whole flow keeps (first, before the messages kept as they are), not agent-private memory."""
    from app.nodes.flow.agent import node as agent_node
    from instruction_engine import is_summary

    monkeypatch.setattr(agent_node, "TRIGGER", ("messages", 5))
    monkeypatch.setattr(agent_node, "KEEP", ("messages", 2))
    p = storage.save_project(simple_agent_project("turn-summary"))
    rt = Runtime(InMemorySaver())
    fake_models.script = ["a1"]
    _, done = await run_turn(rt, p, message="u1")
    cid = done["conversation_id"]
    fake_models.script = ["a2"]
    await run_turn(rt, p, conversation_id=cid, message="u2")
    fake_models.script = ["SUMMARY", "a3"]  # 5 messages before the reply: summarize first
    events, done3 = await run_turn(rt, p, conversation_id=cid, message="u3")

    assert done3["type"] == "done", done3
    asked = next(c for c in fake_models.calls if "live conversation" in str(c[0].content))
    assert "u1" in str(asked[0].content)  # our prompt, and nothing trimmed away
    assert [m["text"] for m in done3["messages"]] == ["u3", "a3"]  # the summary is not a chat message
    assert any(e.get("stage") == "summary.done" for e in events if e["type"] == "trace")
    snap = await rt.graph_for(p).aget_state(rt.config(p.id, cid))
    texts = [m.content for m in snap.values["messages"]]
    assert is_summary(snap.values["messages"][0]) and "SUMMARY" in texts[0]
    assert texts[1:] == ["a2", "u3", "a3"] or texts[1:] == ["u3", "a3"]
    assert sum(is_summary(m) for m in snap.values["messages"]) == 1
    history = await rt.history(p, cid)
    assert all("SUMMARY" not in m["text"] for m in history["messages"])


async def test_summary_kept_in_an_old_session_moves_into_the_history(fake_models):
    from instruction_engine import is_summary

    p = storage.save_project(simple_agent_project("turn-old-summary"))
    rt = Runtime(InMemorySaver())
    fake_models.script = ["a1"]
    _, done = await run_turn(rt, p, message="u1")
    cid = done["conversation_id"]
    graph = rt.graph_for(p)
    config = rt.config(p.id, cid)
    snap = await graph.aget_state(config)
    session = {**snap.values["sessions"]["agent"], "summary": "The user is called Ada."}
    await graph.aupdate_state(config, {"sessions": {"agent": session}})

    fake_models.script = ["a2"]
    await run_turn(rt, p, conversation_id=cid, message="u2")
    sent = fake_models.calls[-1][1:]  # after the system message
    assert is_summary(sent[0]) and "Ada" in sent[0].content
    snap = await graph.aget_state(config)
    assert [m.content for m in snap.values["messages"][1:]] == ["u1", "a1", "u2", "a2"]
    assert "summary" not in snap.values["sessions"]["agent"]


def two_agents(pid: str, history_b: str):
    """Turn 2 goes to agent A, every other turn to agent B; turn 1 opens with a fixed greeting."""
    return project(pid, [
        node("state", "state", variables=[{"name": "turn", "type": "integer", "default": 0}]),
        node("count", "set_state", updates=[{"variable": "turn", "action": "add", "input": 1}]),
        node("route", "router", mode="rules", routes=[{"id": "first", "expression": "state.turn == 1"},
                                                      {"id": "a", "expression": "state.turn == 2"}]),
        node("hello", "replies", replies=[{"id": "r1", "text": "Hello!"}]),
        node("A", "agent", title="A", name="A", model="m"),
        node("B", "agent", title="B", name="B", model="m", history=history_b),
        node("response", "response"),
    ], [
        edge("state", "count"), edge("count", "route"),
        edge("route", "hello", "first", "r1"), edge("route", "A", "a"), edge("route", "B", "else"),
        edge("hello", "response"), edge("A", "response"), edge("B", "response"),
    ])


async def _talk(rt, p, fake_models) -> tuple[str, list[list[str]]]:
    """Greeting, then u2 (A), u3 (B), u4 (B). Returns what B's model was sent on its two turns."""
    _, opened = await run_turn(rt, p)
    cid = opened["conversation_id"]
    seen = []
    for text in ("u2", "u3", "u4"):
        fake_models.script = [f"reply to {text}"]
        _, done = await run_turn(rt, p, conversation_id=cid, message=text)
        assert done["type"] == "done", done
        seen.append([m.content for m in fake_models.calls[-1][1:]])  # after the system message
    return cid, seen[1:]


async def test_an_agent_with_its_own_history_sees_only_the_turns_it_answered(fake_models):
    p = storage.save_project(two_agents("own-history", "own"))
    rt = Runtime(InMemorySaver())
    cid, b_sent = await _talk(rt, p, fake_models)
    assert b_sent == [["u3"], ["u3", "reply to u3", "u4"]]  # no greeting, nothing of agent A
    # The conversation the user sees still has everything, once.
    history = await rt.history(p, cid)
    assert [m["text"] for m in history["messages"]] == \
        ["Hello!", "u2", "reply to u2", "u3", "reply to u3", "u4", "reply to u4"]


async def test_a_shared_history_agent_sees_the_whole_conversation(fake_models):
    p = storage.save_project(two_agents("shared-history", "shared"))
    rt = Runtime(InMemorySaver())
    _, b_sent = await _talk(rt, p, fake_models)
    assert b_sent[0] == ["Hello!", "u2", "reply to u2", "u3"]
