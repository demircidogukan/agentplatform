"""Voice barge-in: the user spoke over a reply. The history keeps only what they heard (POST /chat `interrupted`)."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import storage
from app.runtime.runner import INTERRUPTED_NOTE, Runtime, _interruption
from tests.conftest import edge, node, project, simple_agent_project
from tests.test_turns import run_turn

REPLY = "Kartınız aktif. Limitiniz beş bin lira. Başka bir isteğiniz var mı?"


def sent_ai(fake_models) -> list[str]:
    """The assistant messages the model read in its last call."""
    return [m.content for m in fake_models.calls[-1] if isinstance(m, AIMessage)]


async def test_the_last_reply_is_cut_to_what_was_heard(fake_models):
    p = storage.save_project(simple_agent_project("cut-heard"))
    rt = Runtime(InMemorySaver())
    fake_models.script = [REPLY]
    _, first = await run_turn(rt, p, message="kartım ne durumda")
    cid = first["conversation_id"]

    fake_models.script = ["Tabii, son işlemleriniz şunlar."]
    _, second = await run_turn(rt, p, conversation_id=cid, message="son işlemlerim",
                               interrupted={"heard": "Kartınız aktif. Limitiniz", "node": "agent"})
    assert second["type"] == "done", second
    assert sent_ai(fake_models) == [f"Kartınız aktif. Limitiniz … {INTERRUPTED_NOTE}"]
    assert [m["text"] for m in second["messages"] if m["role"] == "assistant"] == ["Tabii, son işlemleriniz şunlar."]

    history = (await rt.history(p, cid))["messages"]
    cut = history[1]
    assert cut["text"] == "Kartınız aktif. Limitiniz" and cut["interrupted"] is True and cut["node"] == "agent"
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


async def test_nothing_heard_drops_the_reply(fake_models):
    p = storage.save_project(simple_agent_project("cut-nothing"))
    rt = Runtime(InMemorySaver())
    fake_models.script = [REPLY]
    _, first = await run_turn(rt, p, message="kartım ne durumda")
    fake_models.script = ["Buyurun."]
    await run_turn(rt, p, conversation_id=first["conversation_id"], message="bir dakika", interrupted={"heard": ""})
    assert sent_ai(fake_models) == []
    history = (await rt.history(p, first["conversation_id"]))["messages"]
    assert [m["role"] for m in history] == ["user", "user", "assistant"]


async def test_a_cancelled_turn_keeps_the_heard_words_and_frees_the_conversation(fake_models):
    p = storage.save_project(simple_agent_project("cut-cancelled"))
    rt = Runtime(InMemorySaver())
    fake_models.script = [REPLY]
    _, first = await run_turn(rt, p, message="merhaba")
    cid = first["conversation_id"]

    # The client stops reading as soon as the agent starts (the browser aborted the stream).
    fake_models.script = ["Hiç duyulmayacak cevap."]
    events = rt.turn(p, conversation_id=cid, message="limitim ne")
    async for event in events:
        if event["type"] == "node" and event["node"] == "agent":
            break
    await events.aclose()

    fake_models.script = ["Tamam, işlemlerinize bakıyorum."]
    _, third = await run_turn(rt, p, conversation_id=cid, message="boş ver, işlemlerime bak",
                              interrupted={"heard": "Limitiniz beş", "node": "agent"})
    assert third["type"] == "done", third  # the lock was released by the cancelled turn
    history = (await rt.history(p, cid))["messages"]
    texts = [(m["role"], m["text"]) for m in history]
    assert ("assistant", "Hiç duyulmayacak cevap.") not in texts
    assert texts[-3:] == [("assistant", "Limitiniz beş"), ("user", "boş ver, işlemlerime bak"),
                          ("assistant", "Tamam, işlemlerinize bakıyorum.")]


async def test_interrupting_a_question_of_ask_the_user(fake_models):
    p = storage.save_project(project("cut-ask", [
        node("state", "state"),
        node("ask", "human_input", prompt="Adınız nedir? Bir de doğum tarihinizi söyler misiniz?"),
        node("bye", "replies", replies=[{"id": "r", "text": "Teşekkürler {{ state.nodes.ask }}"}]),
        node("response", "response"),
    ], [edge("state", "ask"), edge("ask", "bye", target_handle="r"), edge("bye", "response")]))
    rt = Runtime(InMemorySaver())
    _, asked = await run_turn(rt, p, message="selam")
    assert asked["waiting"] == "ask", asked
    _, answered = await run_turn(rt, p, conversation_id=asked["conversation_id"], message="Ada",
                                 interrupted={"heard": "Adınız nedir?"})
    assert answered["type"] == "done" and answered["messages"][-1]["text"] == "Teşekkürler Ada"
    history = (await rt.history(p, asked["conversation_id"]))["messages"]
    assert [m["text"] for m in history if m.get("interrupted")] == ["Adınız nedir?"]


def test_only_replies_after_the_last_user_message_are_touched():
    old = AIMessage(id="a0", content="eski", name="agent")
    progress = AIMessage(id="a1", content="Bakıyorum.", name="agent", tool_calls=[{"name": "t", "args": {}, "id": "c"}])
    first, second = AIMessage(id="a2", content="Bir.", name="agent"), AIMessage(id="a3", content="İki.", name="other")
    msgs = [HumanMessage(id="h0", content="x"), old, HumanMessage(id="h1", content="y"), progress, first, second]
    edits = _interruption(msgs, {"heard": "Bi", "node": "agent"})
    assert [type(e).__name__ for e in edits] == ["AIMessage", "RemoveMessage"]
    assert edits[0].id == "a2" and edits[0].additional_kwargs == {"interrupted": True, "heard": "Bi"}
    assert edits[1].id == "a3"


def test_chat_api_takes_interrupted(fake_models):
    from fastapi.testclient import TestClient

    from app.main import app

    storage.save_project(simple_agent_project("cut-api"))
    with TestClient(app) as c:
        fake_models.script = [REPLY]
        cid = c.post("/api/v1/agents/cut-api/chat", json={"message": "merhaba"}).json()["conversation_id"]
        fake_models.script = ["Peki."]
        out = c.post("/api/v1/agents/cut-api/chat", json={"conversation_id": cid, "message": "dur",
                                                          "interrupted": {"heard": "Kartınız aktif."}}).json()
        assert out["reply"] == "Peki."
        history = c.get(f"/api/v1/agents/cut-api/conversations/{cid}").json()["messages"]
        assert history[1] == {**history[1], "text": "Kartınız aktif.", "interrupted": True}
