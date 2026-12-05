"""The built-in state.user_message and the "User prompt" of LLM and Agent boxes."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import storage
from app.compiler.validate import validate
from app.runtime.models import Models
from app.runtime.runner import Runtime
from tests.conftest import edge, node, project, simple_agent_project
from tests.test_turns import run_turn


def human_texts(call: list) -> list[str]:
    return [m.content for m in call if isinstance(m, HumanMessage)]


async def test_user_message_follows_the_chat_and_ask_the_user(fake_models):
    p = storage.save_project(project("um-flow", [
        node("state", "state"),
        node("echo", "replies", replies=[{"id": "r1", "text": "said: {{ state.user_message }}"}]),
        node("response", "response"),
    ], [edge("state", "echo", target_handle="r1"), edge("echo", "response")]))
    rt = Runtime(InMemorySaver())
    _, first = await run_turn(rt, p, message="one")
    assert first["messages"][-1]["text"] == "said: one"
    assert "user_message" not in first["var_changes"]
    _, second = await run_turn(rt, p, conversation_id=first["conversation_id"], message="two")
    assert second["messages"][-1]["text"] == "said: two" and second["vars"]["user_message"] == "two"

    asking = storage.save_project(project("um-ask", [
        node("state", "state"),
        node("ask", "human_input", prompt="Name?"),
        node("bye", "replies", replies=[{"id": "r1", "text": "Bye {{ state.user_message }}"}]),
        node("response", "response"),
    ], [edge("state", "ask"), edge("ask", "bye", target_handle="r1"), edge("bye", "response")]))
    _, asked = await run_turn(rt, asking, message="hi")
    _, answered = await run_turn(rt, asking, conversation_id=asked["conversation_id"], message="Ada")
    assert answered["messages"][-1]["text"] == "Bye Ada"


async def test_llm_sends_only_system_and_user_prompt(fake_models):
    p = storage.save_project(project("um-llm", [
        node("state", "state"),
        node("llm", "llm", model="m", system="Sys", prompt="Q: {{ state.user_message }}", include_history=True),
        node("response", "response"),
    ], [edge("state", "llm"), edge("llm", "response")]))
    rt = Runtime(InMemorySaver())
    _, first = await run_turn(rt, p, message="one")
    await run_turn(rt, p, conversation_id=first["conversation_id"], message="two")
    sent = fake_models.calls[-1]  # an old include_history setting is ignored
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]
    assert human_texts(sent) == ["Q: two"]


async def test_agent_user_prompt_changes_only_what_the_model_reads(fake_models):
    p = simple_agent_project("um-agent", variables=[{"name": "tier", "type": "string", "default": "gold"}])
    p.flow.nodes[1].data["prompt"] = "[{{ state.tier }}] {{ state.user_message }}"
    p = storage.save_project(p)
    rt = Runtime(InMemorySaver())
    _, first = await run_turn(rt, p, message="one")
    assert human_texts(fake_models.calls[-1]) == ["[gold] one"]
    _, second = await run_turn(rt, p, conversation_id=first["conversation_id"], message="two")
    assert human_texts(fake_models.calls[-1]) == ["one", "[gold] two"]
    history = await rt.history(p, first["conversation_id"])
    assert [m["text"] for m in history["messages"] if m["role"] == "user"] == ["one", "two"]


async def test_agent_user_prompt_without_a_message(fake_models):
    p = simple_agent_project("um-batch", interactive=False)
    p.flow.nodes[1].data["prompt"] = "Write the report."
    p = storage.save_project(p)
    await run_turn(Runtime(InMemorySaver()), p)
    assert human_texts(fake_models.calls[-1]) == ["Write the report."]


def test_user_message_cannot_be_declared_and_prompt_is_checked(fake_models):
    p = simple_agent_project("um-bad", variables=[{"name": "user_message", "type": "string"}])
    p.flow.nodes[1].data["prompt"] = "{{ broken"
    messages = [i.message for i in validate(p, Models())]
    assert any("'user_message' is taken" in m for m in messages)
    assert any(m.startswith("User prompt:") for m in messages)
