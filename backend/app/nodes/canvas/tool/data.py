"""The Tool box's settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ....schema import Loose, StateUpdate, VarType


class ToolParam(Loose):
    name: str
    type: VarType = "string"
    description: str = ""
    required: bool = True
    enum: list[str] | None = None


class MockCase(Loose):
    label: str = ""
    when: str = ""  # Jinja boolean over args + state; empty = always
    set_state: list[StateUpdate] = Field(default_factory=list)
    output: str = '{"ok": true}'  # Jinja


class KeyValue(Loose):
    name: str = ""
    value: str = ""  # Jinja


class HttpConfig(Loose):
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    url: str = ""  # Jinja over args + state
    headers: list[KeyValue] = Field(default_factory=list)
    query: list[KeyValue] = Field(default_factory=list)
    body: str = "{{ args | tojson }}"  # Jinja; sent as JSON when it parses, else as text
    timeout: float = 30


class McpServer(Loose):
    transport: Literal["http", "sse", "stdio"] = "http"
    url: str = ""  # http / sse
    headers: list[KeyValue] = Field(default_factory=list)
    command: str = ""  # stdio
    args: list[str] = Field(default_factory=list)
    env: list[KeyValue] = Field(default_factory=list)


class KnowledgeFilter(Loose):
    field: str = ""
    op: Literal["eq", "neq", "in", "not_in", "gt", "gte", "lt", "lte"] = "eq"
    value: str = ""  # Jinja; an empty result skips the filter


class ToolGate(Loose):
    """When the model is offered the tool. The agent always has every tool; a closed
    tool is left out of the model call and refused if it is called anyway.
    Same modes as a Condition box, plus "always" and "section": offered while one of
    the sections (instructions, Condition boxes) connected to it is in the prompt.
    An "always" tool with connections counts as "section" (projects made before gates)."""

    mode: Literal["always", "expression", "ai", "similarity", "section"] = "always"
    expression: str = ""  # Jinja boolean over state (the UI compiles rows into it); empty = open
    condition: str = ""  # ai mode: the situation in plain words
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode


class ToolData(Loose):
    title: str = ""
    name: str = ""
    description: str = ""
    kind: Literal["mock", "http", "python", "mcp", "knowledge"] = "mock"
    parameters: list[ToolParam] = Field(default_factory=list)
    # What the user sees before the tool runs: a sentence the model writes ("ai"),
    # the designer's own `progress_text` ("text"; empty = nothing) or nothing ("none")
    progress: Literal["ai", "text", "none"] = "ai"
    progress_text: str = ""
    gate: ToolGate = Field(default_factory=ToolGate)
    # mock
    cases: list[MockCase] = Field(default_factory=list)
    # http
    http: HttpConfig = Field(default_factory=HttpConfig)
    # python: `def run(args, state)` returning the result (any JSON value)
    code: str = ""
    timeout: float = 20
    # mcp
    server: McpServer = Field(default_factory=McpServer)
    mcp_tool: str = ""
    # knowledge: searches a knowledge base. Its name, description and inputs come from the
    # base (compiler/tools.py: resolve_tool); empty top_k / threshold = the base's values.
    kb_id: str = ""
    top_k: int | None = None
    threshold: float | None = None
    filters: list[KnowledgeFilter] = Field(default_factory=list)
    # http / python / mcp / knowledge: what the model sees ({{ result }}; empty = the raw result)
    # and variable updates that can read {{ result }}
    output: str = ""
    set_state: list[StateUpdate] = Field(default_factory=list)
