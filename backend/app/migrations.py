"""Every upgrade of old saved data, in one place. Each one is idempotent and runs on load.

Projects (`upgrade_project`, run by `Project` validation on every load):
  - start box      -> State box (greeting dropped)
  - end boxes      -> the single Response block
  - message boxes  -> Replies boxes with one reply
  - knowledge boxes (agent canvas) -> tools of kind "knowledge"
  - agent / LLM boxes with no user prompt -> "{{ state.user_message }}"

Data files:
  - `migrate_project_models` (app startup): per-project model lists and keys
    -> the shared model list and data/secrets/_models.json
  - `upgrade_kbs` (every knowledge-base list read): tool name, description, top_k, threshold

Old fields still read in place (no rewrite needed), listed so they can be found:
  - `EngineModels.batch_relevance` (schema.py, read by runtime/models.py)
  - LLM box `send_to_chat` (reported by compiler/validate.py)

Tests: tests/test_migrations.py. Add a test with every new upgrade.
"""

from __future__ import annotations

import json
from typing import Callable

from . import storage
from .schema import USER_MESSAGE, ModelProfile, Project


def upgrade_project(project: Project) -> None:
    for upgrade in (upgrade_start_box, upgrade_end_boxes, upgrade_message_boxes, upgrade_knowledge_boxes,
                    upgrade_user_prompts):
        upgrade(project)


def upgrade_start_box(project: Project) -> None:
    """Projects saved before the State box had a "start" box with a greeting."""
    for node in project.flow.nodes:
        if node.type == "start":
            node.type = "state"
            node.data.pop("greeting", None)
            if node.data.get("title") == "Start":
                node.data["title"] = "State"


def upgrade_end_boxes(project: Project) -> None:
    """"End" boxes became the single Response block: merge them into the first one."""
    ends = [n for n in project.flow.nodes if n.type == "end"]
    if not ends:
        return
    keep = next((n for n in project.flow.nodes if n.type == "response"), ends[0])
    gone = {n.id for n in ends if n is not keep}
    keep.type = "response"
    if keep.data.get("title") in (None, "End"):
        keep.data["title"] = "Response"
    project.flow.nodes = [n for n in project.flow.nodes if n.id not in gone]
    seen, edges = set(), []
    for e in project.flow.edges:
        if e.target in gone:
            e.target = keep.id
        key = (e.source, e.sourceHandle, e.target, e.targetHandle)
        if e.source not in gone and key not in seen:
            seen.add(key)
            edges.append(e)
    project.flow.edges = edges


def upgrade_message_boxes(project: Project) -> None:
    """"Send message" boxes became Replies boxes with one reply. A reply ends the turn, so one
    that had boxes after it is then reported by the validator."""
    for node in project.flow.nodes:
        if node.type != "message":
            continue
        title = node.data.get("title")
        title = "Replies" if title in (None, "", "Send message") else title
        node.type = "replies"
        node.data = {"title": title, "replies": [{"id": "reply_1", "label": title, "text": node.data.get("text", "")}]}
        for e in project.flow.edges:
            if e.target == node.id:
                e.targetHandle = "reply_1"


def upgrade_knowledge_boxes(project: Project) -> None:
    """"Knowledge" boxes became tools of kind "knowledge" (name and description now come
    from the knowledge base). Connections stay; "every turn" ones become searches too."""
    for agent in project.flow.nodes:
        for box in (agent.data.get("canvas") or {}).get("nodes", []):
            if box.get("type") != "knowledge":
                continue
            old = box.get("data") or {}
            box["type"] = "tool"
            box["data"] = {"kind": "knowledge", "kb_id": old.get("kb_id", ""),
                           "filters": old.get("filters") or []}


def upgrade_user_prompts(project: Project) -> None:
    """An empty user prompt meant "what the user said": write that out, so the box shows it."""
    for node in project.flow.nodes:
        if node.type in ("agent", "llm") and not str(node.data.get("prompt") or "").strip():
            node.data["prompt"] = f"{{{{ state.{USER_MESSAGE} }}}}"


# ── data files ──


def migrate_project_models() -> None:
    """Earlier projects kept their own model list: move it into the shared one and pin
    every box that used the project default to that model."""
    shared = {m.id: m for m in storage.load_models()}
    secrets = storage.load_model_secrets()
    changed_models = False
    for path in storage.PROJECTS.glob("*.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "models" not in raw and "default_model" not in raw and "engine_models" not in raw:
            continue
        for m in raw.get("models") or []:
            if m.get("id") and m["id"] not in shared:
                shared[m["id"]] = ModelProfile.model_validate(m)
                changed_models = True
        old_secrets = storage.SECRETS / path.name
        if old_secrets.exists():
            for k, v in json.loads(old_secrets.read_text(encoding="utf-8")).items():
                secrets.setdefault(k, v)
            old_secrets.unlink()
        default = raw.get("default_model") or next(iter(shared), None)
        engine = {k: v for k, v in (raw.get("engine_models") or {}).items() if v}
        for n in (raw.get("flow") or {}).get("nodes", []):
            data = n.setdefault("data", {})
            if n.get("type") in ("agent", "llm") or (n.get("type") == "router" and data.get("mode") == "llm"):
                data["model"] = data.get("model") or default
            if n.get("type") == "agent" and engine:
                data["engine_models"] = {**engine, **(data.get("engine_models") or {})}
        for k in ("models", "default_model", "engine_models"):
            raw.pop(k, None)
        storage.write_json(path, raw)
    if changed_models:
        storage.save_models(list(shared.values()))
    if secrets:
        storage.write_json(storage.MODEL_SECRETS, secrets)


def upgrade_kbs(kbs: list[dict], tool_name: Callable[[str, set[str]], str]) -> list[dict]:
    """Knowledge bases made before they were tools lack these fields."""
    taken = {k["tool_name"] for k in kbs if k.get("tool_name")}
    for kb in kbs:
        if not kb.get("tool_name"):
            kb["tool_name"] = tool_name(kb["name"], taken)
            taken.add(kb["tool_name"])
        kb.setdefault("description", "")
        kb.setdefault("top_k", 3)
        kb.setdefault("threshold", 0.3)
    return kbs
