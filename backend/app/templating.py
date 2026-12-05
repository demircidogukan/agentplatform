"""Jinja used everywhere a box holds text or a condition.

Available in templates: `state` (= the conversation variables), `args` (inside a
tool), `today`, `today_weekday`, `now`.
Filters: normalize (case and accent insensitive), digits, add_days(n), to_date, tojson.
The frontend compiles its condition rows to the same expressions (logic.js).
"""

from __future__ import annotations

import datetime as dt
import json
import unicodedata
from typing import Any

from jinja2 import StrictUndefined, Undefined
from jinja2.sandbox import SandboxedEnvironment


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value if value is not None else ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.replace("ı", "i").casefold().strip()


def _digits(value: Any) -> str:
    return "".join(c for c in str(value if value is not None else "") if c.isdigit())


def _to_date(value: Any) -> str:
    """ISO date (YYYY-MM-DD) or "" when the value is not a date."""
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()[:10]
    text = str(value or "").strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(text[:10], fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def _add_days(value: Any, days: Any) -> str:
    base = _to_date(value) or dt.date.today().isoformat()
    return (dt.date.fromisoformat(base) + dt.timedelta(days=int(float(days)))).isoformat()


class _Lenient(Undefined):
    """Missing names render as empty and compare as falsy instead of raising."""

    def __str__(self) -> str:
        return ""

    def __getattr__(self, name: str) -> "_Lenient":
        if name.startswith("__"):
            raise AttributeError(name)
        return self


def _env(undefined: type[Undefined]) -> SandboxedEnvironment:
    env = SandboxedEnvironment(undefined=undefined, autoescape=False, keep_trailing_newline=True)
    env.filters.update(
        normalize=_normalize,
        digits=_digits,
        to_date=_to_date,
        add_days=_add_days,
        tojson=lambda v: json.dumps(v, ensure_ascii=False, default=str),
    )
    return env


ENV = _env(_Lenient)
STRICT_ENV = _env(StrictUndefined)


def base_context(state: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    now = dt.datetime.now()
    return {
        "state": dict(state or {}),
        "today": now.date().isoformat(),
        "today_weekday": now.strftime("%A"),
        "now": now.isoformat(timespec="seconds"),
        **extra,
    }


def render(template: str, context: dict[str, Any]) -> str:
    if not template or ("{" not in template):
        return template or ""
    return ENV.from_string(template).render(**context)


def render_vars(template: str, variables: dict[str, Any]) -> str:
    """`render` with only the conversation variables: the instruction engine's TextRenderer."""
    return render(template, base_context(variables))


def evaluate(expression: str, context: dict[str, Any]) -> Any:
    expression = (expression or "").strip()
    if not expression:
        return True
    if expression.startswith("{{") and expression.endswith("}}"):
        expression = expression[2:-2].strip()
    return ENV.compile_expression(expression)(**context)


def check_syntax(text: str, *, expression: bool = False) -> str | None:
    """None when the template / expression parses, else the error message."""
    try:
        if expression:
            body = text.strip()
            if body.startswith("{{") and body.endswith("}}"):
                body = body[2:-2]
            if body.strip():
                ENV.compile_expression(body)
        elif text:
            ENV.parse(text)
    except Exception as exc:  # TemplateSyntaxError and friends
        return str(exc)
    return None


def coerce(value: Any, kind: str) -> Any:
    """Cast a rendered value to a variable's declared type."""
    if kind in ("number", "integer"):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0
        return int(number) if kind == "integer" else number
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("true", "1", "yes", "evet")
    if kind == "json":
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value
    return "" if value is None else str(value) if not isinstance(value, str) else value
