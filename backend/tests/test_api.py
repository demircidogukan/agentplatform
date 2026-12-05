"""HTTP contract smoke tests: every route group answers with the shape the studio uses."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(fake_models):
    with TestClient(app) as c:
        yield c


def test_project_crud_and_validation(client):
    created = client.post("/api/projects", json={"name": "Api Smoke"}).json()
    pid = created["id"]
    assert pid.startswith("api-smoke")
    assert any(p["id"] == pid for p in client.get("/api/projects").json())

    doc = client.get(f"/api/projects/{pid}").json()
    doc["name"] = "Renamed"
    saved = client.put(f"/api/projects/{pid}", json=doc).json()
    assert saved["project"]["name"] == "Renamed" and isinstance(saved["issues"], list)
    assert client.put(f"/api/projects/{pid}", json={**doc, "id": "other"}).status_code == 400
    assert "issues" in client.post(f"/api/projects/{pid}/validate").json()

    info = client.get(f"/api/projects/{pid}/api-info").json()
    assert info["path"] == f"/api/v1/agents/{pid}/chat"
    assert client.get(f"/api/projects/{pid}/tool-api").json() == {"tools": []}
    assert client.get(f"/api/projects/{pid}/tool-api?format=bad").status_code == 400
    assert client.get(f"/api/projects/{pid}/requests").json()["total"] == 0
    tests = client.get(f"/api/projects/{pid}/tests").json()
    assert tests["scenarios"] == [] and "equals" in tests["ops"]
    assert client.get(f"/api/projects/{pid}/tests/runs").json() == []

    assert client.delete(f"/api/projects/{pid}").json() == {"ok": True}
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert client.get("/api/projects/..%2Fsecrets").status_code == 404


def test_models_view_hides_keys(client):
    view = client.get("/api/models").json()
    assert {m["id"] for m in view["models"]} >= {"m", "e"}
    assert view["keys"]["m"] is True and "test-key" not in str(view)
    assert "relevance" in view["roles"]
    # the studio takes each engine role's model rules from here (same rules validate checks)
    assert set(view["role_rules"]) == set(view["roles"])
    assert view["role_rules"]["relevance"] == {"kinds": ["decision", "chat"], "decisions_api": True}
    assert view["role_rules"]["embedding"] == {"kinds": ["embedding"], "decisions_api": False}


def test_chat_non_streaming_and_streaming(client, fake_models):
    pid = client.post("/api/projects", json={"name": "Api Chat"}).json()["id"]
    doc = client.get(f"/api/projects/{pid}").json()
    doc["flow"]["nodes"][1]["data"]["model"] = "m"
    client.put(f"/api/projects/{pid}", json=doc)

    fake_models.script = ["Hello from the agent."]
    out = client.post(f"/api/v1/agents/{pid}/chat", json={"message": "hi"}).json()
    assert out["reply"] == "Hello from the agent." and out["conversation_id"]
    history = client.get(f"/api/v1/agents/{pid}/conversations/{out['conversation_id']}").json()
    assert history["messages"][0]["text"] == "hi"
    assert client.get(f"/api/v1/agents/{pid}/conversations/unknown").status_code == 404

    fake_models.script = ["Streamed."]
    with client.stream("POST", f"/api/v1/agents/{pid}/chat",
                       json={"conversation_id": out["conversation_id"], "message": "again", "stream": True}) as r:
        body = "".join(r.iter_text())
    assert "event: start" in body and "event: done" in body
    client.delete(f"/api/projects/{pid}")
