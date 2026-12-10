"""Old-format projects and data still load in today's shape (see app/migrations.py)."""

from __future__ import annotations

import json

from app import knowledge, storage
from app.schema import Project


def _project(nodes, edges=()):
    return Project.model_validate({"id": "old", "flow": {"nodes": list(nodes), "edges": list(edges)}})


def _n(nid, typ, **data):
    return {"id": nid, "type": typ, "position": {"x": 0, "y": 0}, "data": data}


def _e(src, dst, **kw):
    return {"id": f"{src}-{dst}", "source": src, "target": dst, **kw}


def test_start_box_becomes_state_without_greeting():
    p = _project([_n("s", "start", title="Start", greeting="Hi")])
    node = p.flow.nodes[0]
    assert node.type == "state"
    assert node.data.get("title") == "State"
    assert "greeting" not in node.data


def test_end_boxes_merge_into_one_response():
    p = _project(
        [_n("s", "state"), _n("a", "agent"), _n("e1", "end"), _n("e2", "end", title="Bye")],
        [_e("a", "e1"), _e("s", "e2"), _e("e2", "a"), _e("s", "e1")],
    )
    types = {n.id: n.type for n in p.flow.nodes}
    assert types == {"s": "state", "a": "agent", "e1": "response"}
    assert p.flow.nodes[2].data["title"] == "Response"
    # e2's edges point at e1 now; duplicates and edges leaving e2 are dropped
    assert sorted((e.source, e.target) for e in p.flow.edges) == [("a", "e1"), ("s", "e1")]


def test_end_box_joins_an_existing_response():
    p = _project([_n("r", "response"), _n("e", "end")], [_e("e", "r")])
    assert [(n.id, n.type) for n in p.flow.nodes] == [("r", "response")]
    assert p.flow.edges == []


def test_message_box_becomes_replies_with_one_reply():
    p = _project([_n("a", "agent"), _n("m", "message", text="Hello")], [_e("a", "m")])
    node = p.flow.nodes[1]
    assert node.type == "replies"
    assert node.data == {"title": "Replies", "replies": [{"id": "reply_1", "label": "Replies", "text": "Hello"}]}
    assert p.flow.edges[0].targetHandle == "reply_1"


def test_knowledge_box_becomes_a_knowledge_tool():
    canvas = {"nodes": [_n("k", "knowledge", kb_id="faq", filters=[{"field": "x"}], title="FAQ")], "edges": []}
    p = _project([_n("a", "agent", canvas=canvas)])
    box = p.flow.nodes[0].data["canvas"]["nodes"][0]
    assert box["type"] == "tool"
    assert box["data"] == {"kind": "knowledge", "kb_id": "faq", "filters": [{"field": "x"}]}


def test_current_projects_are_left_alone():
    nodes = [_n("s", "state", title="State"), _n("r", "response", title="Response")]
    p = _project(nodes, [_e("s", "r")])
    assert [n.model_dump() for n in p.flow.nodes] == [Project.model_validate({"id": "x", "flow": {"nodes": nodes}}).flow.nodes[i].model_dump() for i in range(2)]


def test_project_model_list_moves_into_the_shared_list():
    from app import migrations

    storage.PROJECTS.mkdir(parents=True, exist_ok=True)
    storage.SECRETS.mkdir(parents=True, exist_ok=True)
    raw = {"id": "legacy_models", "name": "L", "default_model": "m_old",
           "models": [{"id": "m_old", "name": "Old", "model": "x/old"}],
           "engine_models": {"checker": "m_old", "summarizer": ""},
           "flow": {"nodes": [_n("a", "agent"), _n("l", "llm", model="m_other"), _n("r", "router", mode="llm")], "edges": []}}
    (storage.PROJECTS / "legacy_models.json").write_text(json.dumps(raw), encoding="utf-8")
    (storage.SECRETS / "legacy_models.json").write_text(json.dumps({"m_old": "sk-old"}), encoding="utf-8")

    migrations.migrate_project_models()

    saved = json.loads((storage.PROJECTS / "legacy_models.json").read_text(encoding="utf-8"))
    assert not {"models", "default_model", "engine_models"} & saved.keys()
    data = {n["id"]: n["data"] for n in saved["flow"]["nodes"]}
    assert data["a"]["model"] == "m_old" and data["a"]["engine_models"] == {"checker": "m_old"}
    assert data["l"]["model"] == "m_other"
    assert data["r"]["model"] == "m_old"
    assert "m_old" in {m.id for m in storage.load_models()}
    assert storage.load_model_secrets()["m_old"] == "sk-old"
    assert not (storage.SECRETS / "legacy_models.json").exists()
    (storage.PROJECTS / "legacy_models.json").unlink()


def test_old_knowledge_bases_get_tool_fields():
    storage.write_json(knowledge._meta_path("legacy_kbs"), [
        {"id": "a", "name": "Ürün SSS"}, {"id": "b", "name": "urun sss", "tool_name": "", "top_k": 7}])
    kbs = knowledge.list_kbs("legacy_kbs")
    assert [k["tool_name"] for k in kbs] == ["search_urun_sss", "search_urun_sss_2"]
    assert [(k["description"], k["top_k"], k["threshold"]) for k in kbs] == [("", 3, 0.3), ("", 7, 0.3)]


def test_empty_user_prompts_are_written_out():
    p = _project([_n("a", "agent"), _n("l", "llm", prompt="  "), _n("c", "llm", prompt="Summarise")])
    assert [n.data["prompt"] for n in p.flow.nodes] == ["{{ state.user_message }}", "{{ state.user_message }}", "Summarise"]


def test_instructions_get_a_keep_open_setting():
    canvas = {"nodes": [_n("matched", "instruction", when="the user is angry"), _n("plain", "instruction", then="Hi"),
                        _n("chosen", "instruction", when="x", keep_open="turn")], "edges": []}
    p = _project([_n("a", "agent", canvas=canvas)])
    boxes = p.flow.nodes[0].data["canvas"]["nodes"]
    assert [b["data"]["keep_open"] for b in boxes] == ["conversation", "turn", "turn"]


def test_context_values_and_glossary_terms_become_sections():
    canvas = {"nodes": [
        _n("cv", "context_value", name="tier", description="customer tier", value="{{ state.tier }}"),
        _n("g", "glossary", terms=[{"name": "FAST", "description": "instant transfer", "synonyms": "anında transfer, "},
                                   {"name": "", "description": "ignored"}]),
        _n("t", "tool", name="x")], "edges": []}
    p = _project([_n("a", "agent", canvas=canvas)])
    out = p.flow.nodes[0].data["canvas"]
    boxes = {b["id"]: b for b in out["nodes"]}
    assert [b["id"] for b in out["nodes"]] == ["cv", "g_0", "g_0_when", "t"]  # facts first
    assert boxes["cv"]["type"] == "instruction"
    assert boxes["cv"]["data"] == {"title": "tier", "then": "tier (customer tier): {{ state.tier }}", "keep_open": "turn"}
    assert boxes["g_0"]["data"] == {"title": "FAST", "keep_open": "conversation",
                                    "then": "FAST (also called: anında transfer): instant transfer"}
    assert boxes["g_0_when"]["data"] == {"title": "FAST", "mode": "mention", "words": ["FAST", "anında transfer"]}
    assert [(e["source"], e["target"], e["data"]) for e in out["edges"]] == [("g_0_when", "g_0", {"role": "trigger"})]
    # running it again changes nothing
    again = Project.model_validate(p.model_dump(mode="json"))
    assert again.flow.nodes[0].data["canvas"] == out


def test_progress_messages_become_the_tools_own_text():
    tool = lambda tid, **d: {"id": tid, "type": "tool", "position": {"x": 0, "y": 0}, "data": {"name": tid, **d}}
    canvas = {"nodes": [tool("a", progress="text", progress_text="One moment."), tool("b", progress="ai"),
                        tool("c", progress="none", progress_text="unused"), tool("d", progress_text="Kept.")],
              "edges": []}
    p = _project([_n("ag", "agent", progress_messages="passthrough", canvas=canvas)])
    data = p.flow.nodes[0].data
    assert "progress_messages" not in data
    boxes = {b["id"]: b["data"] for b in data["canvas"]["nodes"]}
    assert all("progress" not in d for d in boxes.values())
    assert [boxes[k].get("progress_text", "") for k in "abcd"] == ["One moment.", "", "", "Kept."]
