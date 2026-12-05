"""The project document the studio saves and the compiler reads.

A project is a flow (a LangGraph StateGraph drawn on the canvas). Agent nodes carry
their own canvas of behavior boxes (instructions, conditions, tools, glossary...).
Node `data` stays a free dict in the document (the frontend owns its shape); each
node type has a typed model here that the compiler validates it against.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Loose(BaseModel):
    model_config = ConfigDict(extra="allow")


# ── canvas ────────────────────────────────────────────────────────────────────

class Node(Loose):
    id: str
    type: str
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0, "y": 0})
    data: dict[str, Any] = Field(default_factory=dict)


class Edge(Loose):
    id: str
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class Canvas(Loose):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


# ── models ────────────────────────────────────────────────────────────────────

class ModelProfile(Loose):
    """A model in the studio's shared model list (data/models.json). Every project can
    use it; boxes pick it by id. Keys are stored apart (data/secrets/_models.json)."""

    id: str
    label: str = ""
    # What the model is: "chat" is any LLM, "decision" makes yes/no and routing choices
    # (a decision model such as Jev, or an LLM set aside for that), "embedding" powers search.
    kind: Literal["chat", "decision", "embedding"] = "chat"
    tags: list[str] = Field(default_factory=list)  # free labels shown when picking: "fast", "good quality"…
    provider: Literal["openrouter", "openai_compatible"] = "openrouter"
    model: str
    base_url: str | None = None  # openai_compatible only
    reasoning: Literal["off", "low", "medium", "high"] | None = None
    temperature: float | None = None

    @property
    def decisions_api(self) -> bool:
        """A Jev-style model: answers typed questions on OpenRouter's Decisions API, can't chat."""
        name = self.model.lower()
        return self.kind == "decision" and self.provider == "openrouter" and ("typesafe/" in name or "jev" in name)


class EngineModels(Loose):
    """Models an agent's instruction engine uses besides its reply model.
    Values are ModelProfile ids; empty = the engine's built-in default."""

    relevance: str | None = None
    # Older projects only (a raw Decisions model id, "" = off); `relevance` now covers it.
    batch_relevance: str | None = None
    checker: str | None = None
    summarizer: str | None = None
    enrichment: str | None = None
    progress: str | None = None
    embedding: str | None = None


class Project(Loose):
    id: str
    name: str = "Untitled"
    description: str = ""
    interactive: bool = True  # a conversation with a user; False = one input, one run, a result
    flow: Canvas = Field(default_factory=Canvas)
    updated_at: float = 0.0

    @model_validator(mode="after")
    def _upgrade_start_box(self) -> "Project":
        """Projects saved before the State box had a "start" box with a greeting."""
        for node in self.flow.nodes:
            if node.type == "start":
                node.type = "state"
                node.data.pop("greeting", None)
                if node.data.get("title") == "Start":
                    node.data["title"] = "State"
        return self

    @model_validator(mode="after")
    def _upgrade_end_boxes(self) -> "Project":
        """"End" boxes became the single Response block: merge them into the first one."""
        ends = [n for n in self.flow.nodes if n.type == "end"]
        if not ends:
            return self
        keep = next((n for n in self.flow.nodes if n.type == "response"), ends[0])
        gone = {n.id for n in ends if n is not keep}
        keep.type = "response"
        if keep.data.get("title") in (None, "End"):
            keep.data["title"] = "Response"
        self.flow.nodes = [n for n in self.flow.nodes if n.id not in gone]
        seen, edges = set(), []
        for e in self.flow.edges:
            if e.target in gone:
                e.target = keep.id
            key = (e.source, e.sourceHandle, e.target, e.targetHandle)
            if e.source not in gone and key not in seen:
                seen.add(key)
                edges.append(e)
        self.flow.edges = edges
        return self

    @model_validator(mode="after")
    def _upgrade_message_boxes(self) -> "Project":
        """"Send message" boxes became Replies boxes with one reply. A reply ends the turn, so one
        that had boxes after it is then reported by the validator."""
        for node in self.flow.nodes:
            if node.type != "message":
                continue
            title = node.data.get("title")
            title = "Replies" if title in (None, "", "Send message") else title
            node.type = "replies"
            node.data = {"title": title, "replies": [{"id": "reply_1", "label": title, "text": node.data.get("text", "")}]}
            for e in self.flow.edges:
                if e.target == node.id:
                    e.targetHandle = "reply_1"
        return self

    @model_validator(mode="after")
    def _upgrade_knowledge_boxes(self) -> "Project":
        """"Knowledge" boxes became tools of kind "knowledge" (name and description now come
        from the knowledge base). Connections stay; "every turn" ones become searches too."""
        for agent in self.flow.nodes:
            for box in (agent.data.get("canvas") or {}).get("nodes", []):
                if box.get("type") != "knowledge":
                    continue
                old = box.get("data") or {}
                box["type"] = "tool"
                box["data"] = {"kind": "knowledge", "kb_id": old.get("kb_id", ""),
                               "filters": old.get("filters") or []}
        return self


# ── state variables ───────────────────────────────────────────────────────────

VarType = Literal["string", "number", "integer", "boolean", "json"]


class Variable(Loose):
    name: str
    type: VarType = "string"
    default: Any = None
    description: str = ""


# Every flow box saves what it produced under this name: {{ state.nodes.<box id> }}.
# Moving a value into a variable is the Set variables box's job.
OUTPUTS = "nodes"


# ── flow node data ────────────────────────────────────────────────────────────

class StateData(Loose):
    title: str = "State"
    variables: list[Variable] = Field(default_factory=list)


class OutputField(Loose):
    name: str
    type: VarType = "string"
    description: str = ""
    enum: list[str] | None = None


class AgentData(Loose):
    title: str = "Agent"
    name: str = "Assistant"  # how the agent calls itself
    description: str = ""  # personality + general instructions (Jinja)
    model: str | None = None  # ModelProfile id that writes the replies
    engine_models: EngineModels = Field(default_factory=EngineModels)  # the engine's other models
    reasoning_level: Literal["min", "low", "medium", "high", "max"] = "medium"
    max_steps: int = 10
    progress_messages: Literal["encourage", "discourage", "passthrough"] = "encourage"
    check_replies: bool = False
    check_tool_calls: bool = False
    stream: bool = True  # send the reply token by token (interactive projects only)
    canvas: Canvas = Field(default_factory=Canvas)


class LLMData(Loose):
    title: str = "LLM"
    model: str | None = None
    system: str = ""  # Jinja
    prompt: str = ""  # Jinja; empty = what the user said
    include_history: bool = False  # send the conversation before the prompt
    output: Literal["text", "json"] = "text"
    fields: list[OutputField] = Field(default_factory=list)  # output == "json"


class RouteRow(Loose):
    id: str
    label: str = ""
    expression: str = ""  # Jinja boolean (rules mode); the UI compiles condition rows into it
    description: str = ""  # what this route means (llm mode)
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages


class RouterData(Loose):
    title: str = "Router"
    mode: Literal["rules", "llm", "similarity"] = "rules"
    routes: list[RouteRow] = Field(default_factory=list)
    model: str | None = None  # llm mode
    history: int = Field(20, ge=1)  # llm mode: how many recent messages the model sees
    embedding_model: str | None = None  # similarity mode
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode: lowest score that counts



class ResponseData(Loose):
    title: str = "Response"


class ReplyRow(Loose):
    id: str  # the target handle connections arrive on
    label: str = ""
    text: str = ""  # Jinja


class RepliesData(Loose):
    title: str = "Replies"
    replies: list[ReplyRow] = Field(default_factory=list)


class SetStateData(Loose):
    title: str = "Set variables"
    updates: list["StateUpdate"] = Field(default_factory=list)


class HumanInputData(Loose):
    title: str = "Ask the user"
    prompt: str = ""  # Jinja; sent before waiting (optional)


# ── agent canvas data ─────────────────────────────────────────────────────────

class ConditionRow(Loose):
    left: str
    op: str
    value: Any = None


class StateUpdate(Loose):
    variable: str
    action: Literal["set", "add", "copy", "formula"] = "set"
    input: Any = None
    value: str = ""  # compiled Jinja expression (the UI fills it)


class InstructionData(Loose):
    title: str = ""
    when: str = ""
    then: str = ""
    importance: Literal["low", "normal", "high"] = "normal"
    priority: int = 0
    check_reply: bool = False
    check_tool_calls: bool = False
    trigger_examples: list[str] = Field(default_factory=list)
    non_trigger_examples: list[str] = Field(default_factory=list)


class ConditionData(Loose):
    title: str = ""
    mode: Literal["expression", "ai", "similarity"] = "expression"
    expression: str = ""  # Jinja boolean over state (the UI compiles rows into it)
    condition: str = ""  # ai mode: the situation in plain words
    examples: list[str] = Field(default_factory=list)  # similarity mode: example user messages
    threshold: float = Field(0.5, ge=0, le=1)  # similarity mode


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
    consequential: bool = False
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


class TermEntry(Loose):
    name: str
    description: str = ""
    synonyms: str | list[str] = ""


class GlossaryData(Loose):
    title: str = "Glossary"
    terms: list[TermEntry] = Field(default_factory=list)


class ContextValueData(Loose):
    title: str = ""
    name: str
    value: str = ""  # Jinja, rendered each turn
    description: str = ""


SetStateData.model_rebuild()

FLOW_NODE_TYPES = {
    "state": StateData, "agent": AgentData, "llm": LLMData, "router": RouterData,
    "response": ResponseData, "replies": RepliesData,
    "set_state": SetStateData, "human_input": HumanInputData,
}
AGENT_NODE_TYPES = {
    "instruction": InstructionData,
    "condition": ConditionData,
    "tool": ToolData,
    "glossary": GlossaryData,
    "context_value": ContextValueData,
}
LINK_KINDS = {"triggers", "requires", "blocks", "overrides"}
