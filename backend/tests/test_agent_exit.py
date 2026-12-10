"""The Agent's Select slice: section counts in state.sections, exit conditions, and leaving
before the model runs along the one connection from the Select dot (state.exit says why)."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver

from app import storage
from app.compiler.validate import validate
from app.runtime.models import Models
from app.runtime.runner import Runtime
from app.schema import ModelProfile
from tests.conftest import edge, node, project

MODELS = Models([ModelProfile(id="m", model="test/model"), ModelProfile(id="e", kind="embedding", model="test/embed")],
                {"m": "k", "e": "k"})

RUDE = {"id": "x1", "name": "Rude", "when": '(state.sections or {}).get("Guardrail", 0) >= 3',
        "section": "Guardrail", "times": 3}
BYE = {"id": "x2", "name": "Bye", "when": 'state.user_message == "bye"'}


async def run_turn(rt: Runtime, p, **kwargs) -> tuple[list[dict], dict]:
    events = [e async for e in rt.turn(p, **{"conversation_id": None, "message": None, **kwargs})]
    return events, next(e for e in events if e["type"] in ("done", "error"))


def guarded(pid: str, exits: list[dict] | None = None, connect: bool = True) -> object:
    """State → Agent → Response; the Select dot → a Router on state.exit → one of two fixed replies."""
    canvas = {"nodes": [node("g", "instruction", title="Guardrail", when="the user is rude",
                             then="Decline politely and go back to the call.", keep_open="turn")], "edges": []}
    edges = [
        edge("state", "agent"), edge("agent", "response"),
        edge("why", "bye", "bye", "b"), edge("why", "bye", "else", "r"),
        edge("bye", "response"),
    ]
    if connect:
        edges.append(edge("agent", "why", "select"))
    return project(pid, [
        node("state", "state"),
        node("agent", "agent", title="Agent", name="Helper", model="m", canvas=canvas,
             exits=[RUDE, BYE] if exits is None else exits),
        node("why", "router", mode="rules", routes=[{"id": "bye", "expression": 'state.exit == "Bye"'}]),
        node("bye", "replies", replies=[{"id": "r", "text": "Ending the call."}, {"id": "b", "text": "Goodbye!"}]),
        node("response", "response"),
    ], edges)


def said(done: dict) -> list[str]:
    return [m["text"] for m in done["messages"] if m["role"] == "assistant"]


async def test_sections_are_counted_and_the_third_one_leaves_before_the_model(fake_models):
    p = storage.save_project(guarded("exit-turns"))
    rt = Runtime(InMemorySaver())
    cid = None
    for n in (1, 2):
        fake_models.script = [f"Let's stay on topic ({n})."]
        _, done = await run_turn(rt, p, conversation_id=cid, message="you idiot")
        cid = done["conversation_id"]
        assert done["vars"]["sections"] == {"Guardrail": n}
        assert done["vars"]["exit"] == ""  # it answered
        assert said(done)[-1] == f"Let's stay on topic ({n})."

    calls = len(fake_models.calls)
    events, done = await run_turn(rt, p, conversation_id=cid, message="you idiot")
    assert done["type"] == "done", done
    assert done["vars"]["sections"] == {"Guardrail": 3}
    assert done["vars"]["exit"] == "Rude"
    assert said(done)[-1] == "Ending the call."  # the router's else
    assert len(fake_models.calls) == calls  # the reply model was never asked
    assert not any(e["type"] == "token" for e in events)
    assert any(e["type"] == "trace" and e.get("stage") == "exit" and e.get("exit") == "Rude" for e in events)


async def test_a_router_after_select_chooses_by_state_exit(fake_models):
    p = storage.save_project(guarded("exit-router"))
    _, done = await run_turn(Runtime(InMemorySaver()), p, message="bye")
    assert done["type"] == "done", done
    assert done["vars"]["exit"] == "Bye"
    assert said(done) == ["Goodbye!"]


async def test_no_exit_condition_holds_the_agent_answers(fake_models):
    p = storage.save_project(guarded("exit-never", exits=[{"id": "x", "name": "Never", "when": "false"}]))
    fake_models.script = ["Fine."]
    _, done = await run_turn(Runtime(InMemorySaver()), p, message="hello")
    assert done["type"] == "done", done
    assert said(done) == ["Fine."]
    assert done["vars"]["exit"] == ""


def issues(p, level: str = "error") -> list[str]:
    return [i.message for i in validate(p, MODELS) if i.level == level]


def test_exit_conditions_are_checked():
    assert issues(guarded("ok")) == []
    assert any("has no condition yet" in m for m in issues(guarded("no-when", exits=[{"name": "A", "when": ""}])))
    assert any("Exit condition 'A'" in m for m in issues(guarded("bad-when", exits=[{"name": "A", "when": "state.x >="}])))
    assert any("needs a name" in m for m in issues(guarded("no-name", exits=[{"name": "", "when": "true"}])))
    assert any("there twice" in m for m in issues(guarded("twice", exits=[{"name": "A", "when": "true"}] * 2)))


def test_select_has_one_connection_and_it_needs_conditions():
    p = guarded("two")
    p.flow.edges.append(p.flow.edges[-1].model_copy(update={"id": "z", "target": "bye", "targetHandle": "r"}))
    assert any("Only one connection" in m for m in issues(p))
    assert any("no exit condition" in m for m in issues(guarded("bare", exits=[])))
    assert any("never leaves" in m for m in issues(guarded("loose", connect=False), "warning"))


def test_the_reply_dot_still_goes_only_to_response():
    p = guarded("reply-elsewhere")
    p.flow.edges = [e for e in p.flow.edges if not (e.source == "agent" and e.target == "response")]
    p.flow.edges.append(p.flow.edges[0].model_copy(update={"id": "x", "source": "agent", "target": "bye",
                                                           "sourceHandle": None, "targetHandle": "r", "data": {}}))
    assert any("Nothing can run after an Agent" in m for m in issues(p))


def test_unknown_agent_dot_is_an_error():
    p = guarded("odd-dot")
    p.flow.edges.append(p.flow.edges[0].model_copy(update={"id": "y", "source": "agent", "target": "response",
                                                           "sourceHandle": "think", "data": {}}))
    assert any("unknown dot 'think'" in m for m in issues(p))


def test_sections_and_exit_are_reserved_variable_names():
    for name in ("sections", "exit"):
        p = project(f"taken-{name}", [node("state", "state", variables=[{"name": name, "type": "json"}]),
                                      node("response", "response")], [edge("state", "response")])
        assert any(f"'{name}' is taken" in m for m in issues(p))
