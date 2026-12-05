"""Projects and secrets on disk under backend/data/.

    data/projects/<id>.json   the project document
    data/models.json          the shared model list every project picks from
    data/secrets/_models.json {model_id: api_key}, never sent to the browser
    data/runtime/<id>/        caches (instruction enrichment)
    data/checkpoints.db       conversations (LangGraph checkpointer)
    data/requests.db          request log
    data/kbs/, data/tests/    knowledge-base metadata, test scenarios and runs
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .schema import Canvas, Edge, ModelProfile, Node, Project

DATA = Path(os.environ.get("AGENT_STUDIO_DATA") or Path(__file__).resolve().parents[1] / "data")
PROJECTS = DATA / "projects"
SECRETS = DATA / "secrets"
RUNTIME = DATA / "runtime"
CHECKPOINTS = DATA / "checkpoints.db"
REQUESTS_DB = DATA / "requests.db"
KBS = DATA / "kbs"
TESTS = DATA / "tests"
MODELS = DATA / "models.json"
MODEL_SECRETS = SECRETS / "_models.json"

_SAFE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NotFound(KeyError):
    pass


def _check(project_id: str) -> str:
    if not _SAFE.match(project_id):
        raise NotFound(project_id)
    return project_id


_path_locks: dict[Path, threading.RLock] = {}
_path_locks_guard = threading.Lock()


def path_lock(path: Path) -> threading.RLock:
    """The lock for one data file. Hold it around a read-modify-write of that file;
    read_json / write_json take it too (it is reentrant)."""
    key = Path(path).resolve()
    with _path_locks_guard:
        return _path_locks.setdefault(key, threading.RLock())


def read_json(path: Path, default: Any = None) -> Any:
    with path_lock(path):
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any, indent: int | None = 1) -> None:
    """Atomic: written to a temporary file, then moved over the old one."""
    with path_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent, default=str), encoding="utf-8")
        _replace(tmp, path)


def _replace(src: Path, dst: Path, attempts: int = 10) -> None:
    """os.replace, retried: on Windows it fails with "Access denied" while another
    process (antivirus, indexer, a reader) briefly has the target open."""
    for attempt in range(attempts):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.01 * 2 ** min(attempt, 5))


_write = write_json


def list_projects() -> list[dict]:
    out = []
    for p in sorted(PROJECTS.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        out.append({"id": data.get("id", p.stem), "name": data.get("name", p.stem),
                    "description": data.get("description", ""), "updated_at": data.get("updated_at", 0)})
    return sorted(out, key=lambda d: -d["updated_at"])


def load_project(project_id: str) -> Project:
    path = PROJECTS / f"{_check(project_id)}.json"
    if not path.exists():
        raise NotFound(project_id)
    return Project.model_validate_json(path.read_text(encoding="utf-8"))


def save_project(project: Project) -> Project:
    _check(project.id)
    project.updated_at = time.time()
    _write(PROJECTS / f"{project.id}.json", project.model_dump(mode="json"))
    return project


def delete_project(project_id: str) -> None:
    """The project document and its caches (conversations: Runtime.delete_project)."""
    (PROJECTS / f"{_check(project_id)}.json").unlink(missing_ok=True)
    shutil.rmtree(RUNTIME / project_id, ignore_errors=True)


def new_project(name: str, interactive: bool = True) -> Project:
    pid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "project"
    if (PROJECTS / f"{pid}.json").exists():
        pid = f"{pid}-{uuid.uuid4().hex[:6]}"
    models = load_models()

    def first(*kinds: str) -> str | None:  # the template's picks, shown in the studio like any other
        return next((m.id for kind in kinds for m in models if m.kind == kind), None)

    chat = first("chat")
    engine = {"relevance": first("decision", "chat"), "summarizer": chat, "enrichment": chat,
              "progress": chat, "embedding": first("embedding")}
    flow = Canvas(
        nodes=[
            Node(id="state", type="state", position={"x": 0, "y": 0},
                 data={"title": "State", "variables": []}),
            Node(id="agent", type="agent", position={"x": 0, "y": 160},
                 data={"title": "Assistant", "name": "Assistant", "description": "You help users politely and briefly.",
                       "model": chat, "engine_models": engine, "canvas": {"nodes": [], "edges": []}}),
            Node(id="response", type="response", position={"x": 0, "y": 420}, data={"title": "Response"}),
        ],
        edges=[Edge(id="e-state-agent", source="state", target="agent"),
               Edge(id="e-agent-response", source="agent", target="response")],
    )
    return save_project(Project(id=pid, name=name, interactive=interactive, flow=flow))


# ── the shared model list ────────────────────────────────────────────────────

def load_models() -> list[ModelProfile]:
    if not MODELS.exists():
        return []
    data = json.loads(MODELS.read_text(encoding="utf-8"))
    return [ModelProfile.model_validate(m) for m in data.get("models", [])]


def save_models(models: list[ModelProfile]) -> list[ModelProfile]:
    ids = [m.id for m in models]
    if len(set(ids)) != len(ids):
        raise ValueError("Two models share an id")
    _write(MODELS, {"models": [m.model_dump(mode="json") for m in models], "updated_at": time.time()})
    return models


def models_version() -> float:
    """Changes whenever the model list or a key changes (compiled flows are rebuilt then)."""
    return max((p.stat().st_mtime for p in (MODELS, MODEL_SECRETS) if p.exists()), default=0.0)


def kbs_version(project_id: str) -> float:
    path = KBS / f"{_check(project_id)}.json"
    return path.stat().st_mtime if path.exists() else 0.0


def load_model_secrets() -> dict[str, str]:
    if not MODEL_SECRETS.exists():
        return {}
    return json.loads(MODEL_SECRETS.read_text(encoding="utf-8"))


def save_model_secrets(updates: dict[str, str | None]) -> dict[str, str]:
    secrets = load_model_secrets()
    for key, value in updates.items():
        if value:
            secrets[key] = value
        else:
            secrets.pop(key, None)
    _write(MODEL_SECRETS, secrets)
    return secrets


def runtime_dir(project_id: str) -> Path:
    path = RUNTIME / _check(project_id)
    path.mkdir(parents=True, exist_ok=True)
    return path
