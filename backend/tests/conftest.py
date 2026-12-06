"""Shared test setup.

Every test runs against a throw-away data folder (AGENT_STUDIO_DATA is read when
app.storage is imported, so it is set here first) and never touches the network:
`fake_models` swaps the chat models and the engine's LLM client for offline fakes.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AGENT_STUDIO_DATA"] = tempfile.mkdtemp(prefix="agent-studio-test-")
os.environ.pop("OPENROUTER_API_KEY", None)

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

from app import storage  # noqa: E402
from app.schema import ModelProfile, Project  # noqa: E402
from instruction_engine.llm_client import LLMClient  # noqa: E402


# ── offline fakes ─────────────────────────────────────────────────────────────

class ScriptedChatModel(BaseChatModel):
    """Answers with the next scripted AIMessage (a plain reply once the script is used up)."""

    script: list[Any] = []
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.calls.append(list(messages))
        nxt = self.script.pop(0) if self.script else AIMessage(content="Done.")
        if isinstance(nxt, str):
            nxt = AIMessage(content=nxt)
        return ChatResult(generations=[ChatGeneration(message=nxt.model_copy())])


def _default(annotation: Any) -> Any:
    text = str(annotation)
    if "list" in text:
        return []
    if "bool" in text:
        return False
    if "int" in text or "float" in text:
        return 5
    return "ok"


class FakeLLMClient(LLMClient):
    """The instruction engine's model access without HTTP: every instruction is relevant,
    embeddings are deterministic hashes, schema answers are filled with defaults."""

    async def schematic(self, route_name: str, route: Any, schema: Any, prompt: str, system: str | None = None) -> Any:
        if schema.__name__ == "RelevanceAnswers":  # one score per instruction listed as [[id]]
            return schema(answers=[{"id": i, "s": 5} for i in re.findall(r"^\[\[(.+)\]\]$", prompt, re.M)])
        return schema(**{name: _default(f.annotation) for name, f in schema.model_fields.items()})

    async def embed(self, texts: list[str], route_name: str = "embedding") -> list[list[float]]:
        out = []
        for t in texts:
            digest = hashlib.sha256(t.encode()).digest()
            out.append([b / 255 + 0.01 for b in digest[:16]])
        return out

    async def decide(self, state: Any, questions: dict[str, dict[str, Any]], route_name: str = "") -> dict[str, Any]:
        return {qid: {"type": "noul", "noul": 1.0} for qid in questions}


@pytest.fixture
def chat() -> ScriptedChatModel:
    return ScriptedChatModel(script=[], calls=[])


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch, chat: ScriptedChatModel) -> ScriptedChatModel:
    """One chat model profile ("m") with a key, every chat model = `chat`, the engine offline."""
    from app.runtime import models as runtime_models

    storage.save_models([ModelProfile(id="m", model="test/model"),
                         ModelProfile(id="e", kind="embedding", model="test/embed")])
    storage.save_model_secrets({"m": "test-key", "e": "test-key"})
    monkeypatch.setattr(runtime_models, "chat_model", lambda route: chat)
    monkeypatch.setattr(runtime_models, "LLMClient", FakeLLMClient)
    return chat


# ── project builders ──────────────────────────────────────────────────────────

# An agent needs a model for every engine role ("m" and "e" are the test profiles).
ENGINE_MODELS = {"relevance": "m", "summarizer": "m", "progress": "m", "embedding": "e"}


def node(id: str, type: str, **data: Any) -> dict:
    if type == "agent":
        data.setdefault("engine_models", dict(ENGINE_MODELS))
    return {"id": id, "type": type, "position": {"x": 0, "y": 0}, "data": data}


def edge(source: str, target: str, source_handle: str | None = None, target_handle: str | None = None, **data: Any) -> dict:
    return {"id": f"e-{source}-{source_handle or ''}-{target}-{target_handle or ''}", "source": source,
            "target": target, "sourceHandle": source_handle, "targetHandle": target_handle, "data": data}


def project(pid: str, nodes: list[dict], edges: list[dict], interactive: bool = True) -> Project:
    return Project.model_validate({"id": pid, "name": pid, "interactive": interactive,
                                   "flow": {"nodes": nodes, "edges": edges}})


def simple_agent_project(pid: str, canvas: dict | None = None, variables: list[dict] | None = None,
                         interactive: bool = True, stream: bool = True) -> Project:
    """State → Agent → Response."""
    return project(pid, [
        node("state", "state", variables=variables or []),
        node("agent", "agent", title="Agent", name="Helper", description="You help.", model="m", stream=stream,
             canvas=canvas or {"nodes": [], "edges": []}),
        node("response", "response"),
    ], [edge("state", "agent"), edge("agent", "response")], interactive=interactive)
