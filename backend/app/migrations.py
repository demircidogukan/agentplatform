"""Every upgrade of old saved data, in one place. Each one is idempotent and runs on load.

Projects (`upgrade_project`, run by `Project` validation on every load):
  - start box      -> State box (greeting dropped)
  - end boxes      -> the single Response block
  - message boxes  -> Replies boxes with one reply
  - knowledge boxes (agent canvas) -> tools of kind "knowledge"
  - agent / LLM boxes with no user prompt -> "{{ state.user_message }}"
  - instruction boxes with no "keep_open" -> "conversation" if they have a `when` (they
    used to stay in play once matched), else "turn"
  - context value boxes (agent canvas) -> sections that are always on, put first (the model
    follows the rest better when what it should know comes before what it should do)
  - glossary boxes     -> one section per term, opened by a "mention" condition on its name
    and synonyms, kept for the conversation. (Terms were also found in section texts and
    tool results, and by meaning; now only in what the user says.)
  - progress messages: the Agent's "progress_messages" setting is dropped, and a tool's
    "progress" mode goes: its `progress_text` is the message, kept only if the mode was "text"
    (the model no longer writes one)

Data files:
  - `migrate_project_models` (app startup): per-project model lists and keys
    -> the shared model list and data/secrets/_models.json
  - `upgrade_kbs` (every knowledge-base list read): tool name, description, top_k, threshold

Old fields still read in place (no rewrite needed), listed so they can be found:
  - `EngineModels.batch_relevance`, `.enrichment` and `.progress` (schema.py; kept, no longer read)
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
                    upgrade_user_prompts, upgrade_facts_and_terms, upgrade_keep_open, upgrade_progress):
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


def upgrade_facts_and_terms(project: Project) -> None:
    """Context value and glossary boxes became sections of the agent's prompt."""
    for agent in project.flow.nodes:
        canvas = agent.data.get("canvas") or {}
        boxes = canvas.get("nodes", [])
        if not any(b.get("type") in ("context_value", "glossary") for b in boxes):
            continue
        edges = canvas.setdefault("edges", [])
        facts, out, gone = [], [], set()
        for box in boxes:
            data = box.get("data") or {}
            at = box.get("position") or {"x": 0, "y": 0}
            if box.get("type") == "context_value":
                name = str(data.get("name") or "").strip()
                if not name:
                    gone.add(box["id"])
                    continue
                about = f" ({data['description']})" if data.get("description") else ""
                facts.append({**box, "type": "instruction", "data": {
                    "title": data.get("title") or name, "then": f"{name}{about}: {data.get('value', '')}", "keep_open": "turn"}})
            elif box.get("type") == "glossary":
                gone.add(box["id"])
                for i, term in enumerate(data.get("terms") or []):
                    name = str(term.get("name") or "").strip()
                    if not name:
                        continue
                    also = term.get("synonyms") or []
                    also = also if isinstance(also, list) else str(also).split(",")
                    also = [s.strip() for s in also if s.strip()]
                    sid, y = f"{box['id']}_{i}", at.get("y", 0) + i * 140
                    known = f" (also called: {', '.join(also)})" if also else ""
                    out.append({"id": sid, "type": "instruction", "position": {"x": 320, "y": y}, "data": {
                        "title": name, "then": f"{name}{known}: {term.get('description', '')}", "keep_open": "conversation"}})
                    out.append({"id": f"{sid}_when", "type": "condition", "position": {"x": 0, "y": y}, "data": {
                        "title": name, "mode": "mention", "words": [name, *also]}})
                    edges.append({"id": f"{sid}_edge", "source": f"{sid}_when", "target": sid, "data": {"role": "trigger"}})
            else:
                out.append(box)
        canvas["nodes"] = facts + out
        canvas["edges"] = [e for e in edges if e.get("source") not in gone and e.get("target") not in gone]


def upgrade_keep_open(project: Project) -> None:
    """Instructions matched by their `when` used to stay in play for the conversation."""
    for agent in project.flow.nodes:
        for box in (agent.data.get("canvas") or {}).get("nodes", []):
            if box.get("type") != "instruction":
                continue
            data = box.setdefault("data", {})
            if not data.get("keep_open"):
                data["keep_open"] = "conversation" if str(data.get("when") or "").strip() else "turn"


def upgrade_progress(project: Project) -> None:
    """A message before a tool runs is now only the tool's own text: no agent-wide mode, and
    no sentence written by a model ("ai")."""
    for agent in project.flow.nodes:
        if agent.type != "agent":
            continue
        agent.data.pop("progress_messages", None)
        for box in (agent.data.get("canvas") or {}).get("nodes", []):
            data = box.get("data") or {}
            if box.get("type") != "tool" or "progress" not in data:
                continue
            if data.pop("progress") != "text":
                data["progress_text"] = ""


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
