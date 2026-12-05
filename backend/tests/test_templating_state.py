"""templating.py (Jinja helpers) and compiler/state.py (state-update rows, merge_vars)."""

from __future__ import annotations

import datetime as dt

from app.compiler.state import apply_updates, merge_vars
from app.schema import StateUpdate
from app.templating import base_context, check_syntax, coerce, evaluate, render


def test_render_reads_state_and_tolerates_missing_names():
    ctx = base_context({"name": "Ada"})
    assert render("Hi {{ state.name }}", ctx) == "Hi Ada"
    assert render("[{{ state.missing.deeper }}]", ctx) == "[]"
    assert render("no braces", ctx) == "no braces"
    assert render("", ctx) == ""


def test_filters():
    ctx = base_context({"x": "İstanbul Ç", "phone": "+90 (555) 12"})
    assert render("{{ state.x | normalize }}", ctx) == "istanbul c"
    assert render("{{ state.phone | digits }}", ctx) == "9055512"
    assert render("{{ '05.03.2026' | to_date }}", ctx) == "2026-03-05"
    assert render("{{ '2026-03-05' | add_days(2) }}", ctx) == "2026-03-07"
    assert render("{{ {'a': 1} | tojson }}", ctx) == '{"a": 1}'
    assert base_context()["today"] == dt.date.today().isoformat()


def test_evaluate_expressions():
    ctx = base_context({"n": 3, "ok": True})
    assert evaluate("state.n > 2", ctx) is True
    assert evaluate("{{ state.n == 3 and state.ok }}", ctx) is True
    assert evaluate("", ctx) is True  # empty = always
    assert not evaluate("state.unknown", ctx)


def test_check_syntax():
    assert check_syntax("Hello {{ state.x }}") is None
    assert check_syntax("Hello {{ state.x ") is not None
    assert check_syntax("state.n > ", expression=True) is not None
    assert check_syntax("{{ state.n > 1 }}", expression=True) is None


def test_coerce():
    assert coerce("3.7", "integer") == 3
    assert coerce("3.5", "number") == 3.5
    assert coerce("abc", "number") == 0
    assert coerce("evet", "boolean") is True
    assert coerce("no", "boolean") is False
    assert coerce('{"a": 1}', "json") == {"a": 1}
    assert coerce("not json", "json") == "not json"
    assert coerce(None, "string") == ""
    assert coerce(5, "string") == "5"


def test_apply_updates_rows_see_previous_rows():
    types = {"count": "integer", "label": "string", "copy": "string", "data": "json"}
    rows = [
        StateUpdate(variable="count", action="add", input=2),
        StateUpdate(variable="label", action="formula", value="'n=' ~ state.count"),
        StateUpdate(variable="copy", action="copy", input="code"),
        StateUpdate(variable="data", action="copy", input="result.items"),
        StateUpdate(variable="", action="set", input="ignored"),
    ]
    changed = apply_updates(rows, {"count": 1}, types, args={"code": "X1"}, result={"items": [1, 2]})
    assert changed == {"count": 3, "label": "n=3", "copy": "X1", "data": [1, 2]}


def test_apply_updates_copy_state_path_and_set():
    types = {"answer": "string", "flag": "boolean"}
    current = {"nodes": {"llm1": {"answer": "yes"}}}
    rows = [StateUpdate(variable="answer", action="copy", input="state.nodes.llm1.answer"),
            StateUpdate(variable="flag", action="set", input="true")]
    assert apply_updates(rows, current, types) == {"answer": "yes", "flag": True}


def test_merge_vars_keeps_parallel_box_outputs():
    left = {"a": 1, "nodes": {"x": "from x"}}
    right = {"b": 2, "nodes": {"y": "from y"}}
    assert merge_vars(left, right) == {"a": 1, "b": 2, "nodes": {"x": "from x", "y": "from y"}}
    assert merge_vars(None, {"a": 1}) == {"a": 1}
