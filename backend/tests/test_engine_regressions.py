"""Regression tests for the reliability fixes (REFACTOR_REPORT.md C1–C4)."""

from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage

from app import testing
from instruction_engine import Instruction, InstructionMiddleware, ModelRoutes
from instruction_engine.llm_client import LLMClient, _shared_http
from instruction_engine.selection import TurnContext
from tests.conftest import FakeLLMClient


def middleware(**kwargs) -> InstructionMiddleware:
    return InstructionMiddleware(instructions=[Instruction(id="greet", when="always", then="Say hi")],
                                 llm=FakeLLMClient(ModelRoutes()), **kwargs)


async def test_c1_tool_returned_instructions_stay_on_their_turn():
    mw = middleware()
    shared_before = set(mw.selector.instructions)
    a = TurnContext(messages=[HumanMessage("hi")], session={})
    b = TurnContext(messages=[HumanMessage("hello")], session={})
    a.tool_returned_instructions.append({"content": "Mention the fee.", "_tool": "quote"})

    await mw.selector.update(a)
    await mw.selector.update(b)

    assert set(mw.selector.instructions) == shared_before  # nothing leaked into the shared selector
    assert [e.instruction.then for e in a.matched] == ["Mention the fee."]
    assert b.matched == []


async def test_c2_turns_that_never_finish_are_dropped():
    mw = middleware()
    state = {"messages": [HumanMessage("hi")]}
    first = await mw.abefore_agent(state, None)
    assert first["instruction_turn_id"] in mw._turns

    # The turn failed (no aafter_agent). Once it is older than the TTL, the next turn drops it.
    mw._turns[first["instruction_turn_id"]].started_at -= mw.settings.turn_ttl_seconds + 1
    second = await mw.abefore_agent(state, None)
    assert set(mw._turns) == {second["instruction_turn_id"]}

    await mw.aafter_agent({**state, "instruction_turn_id": second["instruction_turn_id"]}, None)
    assert mw._turns == {}


async def test_c3_llm_clients_share_one_connection_pool():
    a, b = LLMClient(ModelRoutes()), LLMClient(ModelRoutes())
    assert not hasattr(a, "_http") and not hasattr(b, "_http")
    pool = _shared_http()
    await a.aclose()
    assert _shared_http() is pool and not pool.is_closed


async def test_c4_test_runs_are_held_until_they_finish(monkeypatch):
    release = asyncio.Event()

    async def fake_run(run):
        await release.wait()

    runner = testing.TestRunner(convs=None)  # type: ignore[arg-type]
    monkeypatch.setattr(runner, "_run", fake_run)
    monkeypatch.setattr("app.testing.load_suite", lambda pid: {"settings": {}, "scenarios": [{"id": "s", "name": "S"}]})
    runner.start("p", None)
    assert len(runner._tasks) == 1
    release.set()
    await asyncio.sleep(0.01)
    assert runner._tasks == set()


def test_one_chat_model_factory_keeps_each_callers_behaviour():
    from app.runtime.models import chat_model
    from instruction_engine import OPENROUTER_URL, Route

    app_or = chat_model(Route("a/b", reasoning="low", temperature=0.2, base_url=OPENROUTER_URL, api_key="k"))
    assert app_or.extra_body == {"usage": {"include": True}, "reasoning": {"effort": "low"}}
    assert app_or.stream_usage is True and app_or.temperature == 0.2 and app_or.model_name == "a/b"

    # "off" in ⚙ Models really turns thinking off ("minimal" still thinks on Claude).
    from app.runtime.models import route_for
    from app.schema import ModelProfile
    off = route_for(ModelProfile(id="f", kind="chat", provider="openrouter", model="anthropic/x", reasoning="off"), {"f": "k"})
    assert chat_model(off).extra_body["reasoning"] == {"enabled": False}

    app_local = chat_model(Route("m", base_url="http://127.0.0.1:1234/v1"))
    assert app_local.extra_body is None and app_local.openai_api_key.get_secret_value() == "none"

    engine = LLMClient(ModelRoutes(), api_key="k").chat_model(Route("x/y", provider={"sort": "latency"}))
    assert engine.extra_body == {"usage": {"include": True}, "provider": {"sort": "latency"}}
    assert not engine.stream_usage
