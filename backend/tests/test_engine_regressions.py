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

    await mw.selector.update(a, [])
    await mw.selector.update(b, [])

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
