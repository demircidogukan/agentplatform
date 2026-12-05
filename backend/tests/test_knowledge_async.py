"""Knowledge bases end to end, offline: an in-memory Qdrant and a fake embedding server."""

from __future__ import annotations

import hashlib

import httpx
import pytest
from fastapi.testclient import TestClient

from app import knowledge, storage
from app.main import app
from app.schema import ModelProfile
from instruction_engine import llm_client

SERVER = "http://embed.local/v1"


def _vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.lower().encode()).digest()
    return [b / 255 for b in digest[:8]]


@pytest.fixture
def kb_env(monkeypatch):
    from qdrant_client import QdrantClient

    qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(knowledge, "client", lambda: qdrant)
    seen: dict = {"auth": [], "fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"].append(request.headers.get("authorization"))
        if seen["fail"]:
            return httpx.Response(400, text="bad model")
        import json

        body = json.loads(request.content)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _vector(t)} for i, t in enumerate(body["input"])]})

    monkeypatch.setattr(llm_client, "_shared_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-openrouter-secret")
    storage.save_models([ModelProfile(id="emb", name="Emb", model="emb-1", provider="openai_compatible", base_url=SERVER)])
    yield seen


async def test_import_then_search(kb_env):
    kb = knowledge.create_kb("kbasync", "FAQ", "emb", "")
    records = knowledge.parse_file("faq.json", '[{"question": "Kart limiti nedir", "answer": "10.000 TL", "segment": "vip"},'
                                               ' {"question": "Şube saatleri", "answer": "09-17", "segment": "all"}]')
    saved = await knowledge.import_records("kbasync", kb["id"], records, "replace")
    assert saved["count"] == 2 and saved["fields"]["segment"]["type"] == "text"

    found = await knowledge.search(knowledge.get_kb("kbasync", kb["id"]), "Kart limiti nedir\n10.000 TL",
                                   [{"field": "segment", "op": "eq", "value": "vip"}], top_k=5, threshold=0)
    assert [r["answer"] for r in found] == ["10.000 TL"]
    # a custom server without a key gets no key, never the OpenRouter one
    assert set(kb_env["auth"]) == {None}


async def test_embedding_errors_become_knowledge_errors(kb_env):
    kb = knowledge.create_kb("kbasync2", "FAQ", "emb", "")
    kb_env["fail"] = True
    with pytest.raises(knowledge.KnowledgeError, match=r"Embedding request failed \(400\)"):
        await knowledge.import_records("kbasync2", kb["id"], [{"id": None, "question": "q", "answer": "a", "fields": {}}], "replace")


def test_api_import_and_search(kb_env):
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "kb api"}).json()["id"]
        kb = client.post(f"/api/projects/{pid}/kbs", json={"name": "FAQ", "embedding_model": "emb"}).json()
        r = client.post(f"/api/projects/{pid}/kbs/{kb['id']}/import",
                        json={"filename": "f.csv", "content": "question,answer\nHello,World\n"})
        assert r.status_code == 200 and r.json()["count"] == 1
        r = client.post(f"/api/projects/{pid}/kbs/{kb['id']}/search", json={"query": "Hello\nWorld", "threshold": 0})
        assert r.status_code == 200 and r.json()["results"][0]["answer"] == "World"
        kb_env["fail"] = True
        r = client.post(f"/api/projects/{pid}/kbs/{kb['id']}/search", json={"query": "other"})
        assert r.status_code == 400 and "Embedding request failed" in r.json()["detail"]
