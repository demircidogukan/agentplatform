"""Regression tests for the I/O reliability fixes (REFACTOR_REPORT.md C5–C9)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app import conversations, knowledge, storage, testing
from app.main import app
from app.runtime.runner import Runtime
from app.schema import ModelProfile
from instruction_engine.stages import _merge_cache
from tests.conftest import simple_agent_project


def in_threads(fn, n: int = 20) -> None:
    threads = [threading.Thread(target=fn, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_c5_request_log_uses_one_connection_and_survives_threads():
    in_threads(lambda i: conversations.ConversationService._log(
        f"req_t{i}", "log-threads", time.time(), "api", "", "", f"c{i}", "hi", ["ok"], "ok", 200, None, 1, {}))
    con = conversations._conn
    assert conversations.list_requests("log-threads")["total"] == 20
    assert conversations._conn is con  # reused, not reopened per call
    conversations.delete_project_log("log-threads")


def test_c6_concurrent_knowledge_base_creation_keeps_every_base():
    in_threads(lambda i: knowledge.create_kb("kb-race", f"Base {i}"))
    kbs = knowledge.list_kbs("kb-race")
    assert len(kbs) == 20 and len({k["tool_name"] for k in kbs}) == 20
    knowledge._meta_path("kb-race").unlink()


def test_c6_concurrent_test_runs_are_all_persisted():
    runner = testing.TestRunner(convs=None)  # type: ignore[arg-type]
    in_threads(lambda i: runner._persist({"id": f"run_{i}", "project_id": "runs-race", "started": i, "results": []}))
    assert len(runner.runs("runs-race")) == 20
    assert not list(testing.TESTS_DIR.glob("runs-race*.tmp"))
    testing.delete_project("runs-race")


def test_c7_enrichment_cache_writes_merge(tmp_path):
    path = tmp_path / "enrichment.json"
    _merge_cache(path, {"agent_a": 1})
    _merge_cache(path, {"agent_b": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"agent_a": 1, "agent_b": 2}


async def test_c8_deleting_a_project_deletes_its_conversations(fake_models):
    p = storage.save_project(simple_agent_project("del-conv"))
    other = storage.save_project(simple_agent_project("del-conv-other"))
    rt = Runtime(InMemorySaver())
    cids = {}
    for proj in (p, other):
        async for e in rt.turn(proj, conversation_id=None, message="hi"):
            if e["type"] == "done":
                cids[proj.id] = e["conversation_id"]
    assert await rt.delete_project("del-conv") == 1
    assert await rt.history(p, cids["del-conv"]) is None
    assert await rt.history(other, cids["del-conv-other"]) is not None  # a project whose id starts the same is untouched


async def test_c9_conversation_lock_is_released_and_dropped(fake_models):
    p = storage.save_project(simple_agent_project("lock-drop"))
    rt = Runtime(InMemorySaver())
    gen = rt.turn(p, conversation_id=None, message="hi")
    first = await anext(gen)
    assert first["type"] == "start" and rt._locks  # held while the turn runs
    await gen.aclose()  # the caller stopped reading
    assert rt._locks == {}
    events = [e async for e in rt.turn(p, conversation_id=None, message="again")]
    assert events[-1]["type"] == "done" and rt._locks == {}


def test_c8_c9_api_delete_and_model_errors(fake_models):
    storage.save_models(storage.load_models() + [ModelProfile(id="nokey", model="x/y")])
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Api Delete"}).json()["id"]
        doc = client.get(f"/api/projects/{pid}").json()
        doc["flow"]["nodes"][1]["data"]["model"] = "m"
        client.put(f"/api/projects/{pid}", json=doc)
        fake_models.script = ["hi"]
        cid = client.post(f"/api/v1/agents/{pid}/chat", json={"message": "hi"}).json()["conversation_id"]
        assert storage.runtime_dir(pid).exists()

        doc["flow"]["nodes"][1]["data"]["model"] = "nokey"  # a model without a key: ModelError, not a 500
        client.put(f"/api/projects/{pid}", json=doc)
        r = client.get(f"/api/v1/agents/{pid}/conversations/{cid}")
        assert r.status_code == 422 and "needs an OpenRouter key" in r.json()["detail"]

        assert client.delete(f"/api/projects/{pid}").json() == {"ok": True}
        assert not (storage.RUNTIME / pid).exists()
        recreated = client.post("/api/projects", json={"name": "Api Delete"}).json()
        assert recreated["id"] == pid
        doc["flow"]["nodes"][1]["data"]["model"] = "m"
        client.put(f"/api/projects/{pid}", json={**doc, "updated_at": 0})
        assert client.get(f"/api/v1/agents/{pid}/conversations/{cid}").status_code == 404  # old conversation gone
        client.delete(f"/api/projects/{pid}")


def test_write_json_retries_when_windows_denies_the_replace(tmp_path, monkeypatch):
    real = Path.replace
    failures = {"left": 2}

    def flaky(self, target):
        if failures["left"]:
            failures["left"] -= 1
            raise PermissionError(5, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    storage.write_json(tmp_path / "x.json", {"a": 1})
    assert storage.read_json(tmp_path / "x.json") == {"a": 1}
    assert failures["left"] == 0
