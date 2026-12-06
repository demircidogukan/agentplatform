"""Prompt preview: the Agent box's prompt for a message, variables and set check results."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app
from conftest import edge, node, simple_agent_project


@pytest.fixture
def client(fake_models):
    with TestClient(app) as c:
        yield c


def _project():
    canvas = {
        "nodes": [
            node("hello", "instruction", title="Hello", then="Greet {{ state.name }}."),
            node("vip", "instruction", title="VIP", then="Thank them for being a VIP."),
            node("is_vip", "condition", mode="expression", expression="state.vip"),
            node("card", "instruction", title="Card", then="Block the card."),
            node("says_card", "condition", mode="mention", words=["card"]),
            node("died", "instruction", title="Died", then="Offer condolences.", when="the customer has died"),
        ],
        "edges": [edge("is_vip", "vip"), edge("says_card", "card", role="trigger")],
    }
    return simple_agent_project("preview", canvas=canvas, variables=[
        {"name": "name", "type": "string", "default": "Ada"}, {"name": "vip", "type": "boolean", "default": "false"}])


def _preview(client, **body):
    project = _project()
    storage.save_project(project)
    r = client.post("/api/projects/preview/agents/agent/preview",
                    json={"project": project.model_dump(mode="json"), **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_preview_never_calls_a_model(client, monkeypatch):
    from instruction_engine.llm_client import LLMClient

    def boom(*args, **kwargs):
        raise AssertionError("a model was called")

    for name in ("schematic", "decide", "similarity"):
        monkeypatch.setattr(LLMClient, name, boom)
    out = _preview(client, message="my father died, block the card")
    assert out["warnings"] == [] and "died" not in out["in_play"] and "card" in out["in_play"]
    assert out["matched"] == {"says_card": "card"}
    out = _preview(client, message="hello", assume={"died": True})
    assert "Offer condolences." in "\n".join(out["system"]) and out["matched"] == {}


def test_preview_follows_message_and_variables(client):
    out = _preview(client, message="hello")
    system = "\n".join(out["system"])
    assert "Greet Ada." in system and "VIP" not in system and "Block the card" not in system
    assert out["user_message"] == "hello" and out["warnings"] == []

    out = _preview(client, message="I lost my card", state={"vip": "true", "name": "Bo"})
    system = "\n".join(out["system"])
    assert "Greet Bo." in system and "Thank them for being a VIP." in system and "Block the card." in system
    assert {"hello", "vip", "card"} <= set(out["in_play"])


def test_preview_assumed_checks_win(client):
    out = _preview(client, message="I lost my card", assume={"says_card": False, "is_vip": True})
    system = "\n".join(out["system"])
    assert "Thank them for being a VIP." in system and "Block the card" not in system
    assert out["verdicts"]["says_card"] == {"ok": False, "by": "assumed", "why": ""}


def test_preview_unknown_agent(client):
    storage.save_project(_project())
    assert client.post("/api/projects/preview/agents/nope/preview", json={"message": "x"}).status_code == 422


def test_chat_reports_what_was_sent_only_to_the_studio(client, fake_models):
    storage.save_project(_project())

    def sent(headers):
        r = client.post("/api/v1/agents/preview/chat", json={"message": "I lost my card", "stream": True}, headers=headers)
        events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert events[-1]["type"] == "done", events[-1]
        return [e for e in events if e.get("event") == "sent"]

    [call] = sent({"X-Source": "studio"})
    assert "Block the card." in call["system"][0] and call["node"] == "agent"
    assert call["messages"] == [{"role": "human", "content": "I lost my card"}] and call["tools"] == []
    assert sent({}) == []  # outside callers get no prompts
