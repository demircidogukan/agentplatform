# Agent Studio backend (LangGraph)

FastAPI + LangGraph. A project is a flow drawn on the canvas; the compiler turns it into
a LangGraph `StateGraph`. Agent boxes run `create_agent` with the **instruction engine**
middleware (the former Parlant pipeline, renamed).

## Setup

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

`OPENROUTER_API_KEY` is read from the environment, `backend/.env` or the repo-level `env` file.
Example run without the server: `.venv\Scripts\python examples\run_example.py`.

The bank example's `get_card_limits` / `get_recent_transactions` tools call the MCP server in
`mcp_servers/bank.py` (demo data). Start it in a second terminal, or those two tools answer with an error:

```powershell
.venv\Scripts\python -m mcp_servers.bank   # http://127.0.0.1:8100/mcp
```

## Tests

```powershell
uv pip install --python .venv -r requirements-dev.txt
.venv\Scripts\python -m pytest        # offline: models are faked in tests/conftest.py
.venv\Scripts\python -m ruff check .
```

## Layout

```
instruction_engine/   per-turn instruction selection (LangChain AgentMiddleware)
app/
  main.py             app setup: env, lifespan (runtime, conversations, tests), CORS, routers
  api/                HTTP routes, one APIRouter per area; deps.py = shared lookups
    projects.py       CRUD, validate, API page, tool contract downloads
    models.py         shared model list + keys
    knowledge.py      knowledge bases (Qdrant)
    tools.py          MCP discovery, trying a Python tool
    chat.py           /api/v1/agents/{id}/chat (JSON or SSE) + conversation history
    request_log.py    request log
    scenarios.py      scenario test suite + runs
  migrations.py       every upgrade of old saved data (projects, model list, knowledge bases)
  schema.py           project document: flow canvas, model profiles, shared value types
  templating.py       Jinja (state, args, today…; normalize, digits, add_days, to_date)
  nodes/              one folder per box type; adding a type = adding a folder
    base.py           FlowNode / CanvasBox base classes, shared helpers
    __init__.py       registry: finds flow/<type>/node.py and canvas/<type>/node.py (each exports NODE)
    flow/<type>/      flow boxes: state, agent, llm, router, set_state, human_input, replies, response
                      node.py = settings (Data), graph part (compile), checks (validate)
      agent/canvas.py an Agent box's canvas → Instructions, Links, glossary, tools
    canvas/<type>/    boxes inside an agent: instruction, condition, tool, glossary, context_value
      tool/runtime.py tools at run time (mock cases, HTTP, Python, MCP, knowledge search)
  compiler/
    build.py          project → StateGraph: compiles each box's part and wires the connections
    validate.py       project-wide checks, then each box's own; issues shown on the canvas
  runtime/
    models.py         model profiles → chat models / engine routes
    runner.py         one conversation turn → event stream
  storage.py          data/projects, data/secrets, data/checkpoints.db (conversations)
```

## Flow boxes (Phase 1)

| type | does | goes next |
|---|---|---|
| `state` | entry box: declares variables + defaults (plus the built-in `user_message`) | its connections |
| `agent` | tool-using agent with its own canvas of instructions | its connections |
| `llm` | one prompt → text or JSON fields, kept as the box's output (never answers the user) | its connections |
| `router` | rules (Jinja per route, first true wins) a decision model (Jev, or an LLM added as a decision model), or embedding similarity to example messages | the connection leaving the chosen route handle (`else` if none) |
| `replies` | several fixed replies, one incoming dot each | the Response block only |
| `response` | the single block where turns end (old `end` boxes are upgraded) | — |

### Who answers the user

A project is **interactive** or not (chosen when it is created).

- Interactive: only agents and fixed replies (`replies`, the `human_input` question) talk
  to the user. An agent connects only to the Response block, a path has at most one agent, and no
  parallel branch may run alongside the way to an agent. Each agent has a `stream` switch.
- Not interactive: one input, one run (no `conversation_id`). No fixed replies or questions, nothing
  streams, and boxes may follow an agent (they read its answer from its output). Still one agent per path.

Several connections out of one box run in parallel. Every user message runs the flow from State, and so does opening a conversation without a message.
For a greeting on the first turn, count turns in a variable (set_state box: add 1) and route `state.turn == 1` to a fixed reply (`replies` box).

### The user message

`state.user_message` is a built-in variable: what the user said last. State writes it on every run (empty
when the run has no message) and `human_input` writes the answer. Boxes only read it, and a project can't
declare a variable with that name. `var_changes` leaves it out.

- `llm`: "User prompt" (`prompt`) is the user message it sends, next to the system prompt; it is
  `{{ state.user_message }}` unless you write something else. It does not see the conversation.
- `agent`: "User prompt" (`prompt`) is what the model reads in place of this turn's user message, e.g.
  `Customer tier: {{ state.tier }}. {{ state.user_message }}`; it too defaults to `{{ state.user_message }}`. The history keeps the real
  message, and the instruction engine picks instructions and tools from the real one.
- `agent` models: the conversation model and every engine role (`engine_models`: relevance, summarizer,
  enrichment, progress, embedding) are picked from the shared model list. There are no built-in fallbacks;
  an empty role is a validation error. With a Decisions model for relevance, reasoning level `max` judges
  instructions one by one with the conversation model.

### Box outputs

Every box that runs saves what it produced in `state.nodes.<box id>` (the last run wins; it stays
for the rest of the conversation). No box has a "save to" setting: copy a value into a variable with
a Set variables box (`copy`, or a formula). Tools still update variables themselves.

| box | `state.nodes.<id>` |
|---|---|
| `state` | the user message of the run (empty when there is none) |
| `agent` | its answer |
| `llm` | the text, or `{field: value}` for JSON |
| `router` | `{route, label}` |
| `set_state` | `{variable: new value}` |
| `replies` | the text sent |
| `human_input` | the user's answer |

`nodes` is therefore not allowed as a variable name, and `var_changes` leaves it out.

## Agent canvas boxes

`instruction` (when / then, importance, priority), `condition` (expression in code, or AI-judged),
`tool` (mock), `glossary`, `context_value`. Edges: instruction–tool = uses; condition→instruction = only when;
instruction→instruction = `data.kind` of `triggers` / `requires` (default) / `blocks` / `overrides`.

## Names (Parlant → here)

| Parlant | instruction_engine |
|---|---|
| guideline / rule (condition, content) | `Instruction` (`when`, `then`) |
| weight | `importance` (low / normal / high) |
| effort | `reasoning_level` |
| signals / anti_signals | `trigger_examples` / `non_trigger_examples` |
| indexing | enrichment |
| recall | semantic prefilter |
| rank / Jev decision | relevance check (per instruction / batch) |
| discovered set | active set |
| entailment / dependency / exclusion / priority | `triggers` / `requires` / `blocks` / `overrides` |
| preamble | progress message |
| compaction | history summary |
| `Term`, `ContextVariable` | `GlossaryTerm`, `ContextValue` |

## API

- `GET/POST /api/projects`, `GET/PUT/DELETE /api/projects/{id}` (PUT returns validation issues)
- `POST /api/projects/{id}/validate`, `GET/PUT /api/projects/{id}/secrets` (keys are write-only)
- `POST /api/v1/agents/{id}/chat` `{conversation_id?, message?, state?, trace_id?, stream?}`:
  no `conversation_id` starts one (no message = the flow speaks first). `stream: true` → Server-Sent Events:
  `start`, `node`, `token`, `message`, `tool`, `trace`, `done`, `error` (see `app/runtime/runner.py`).
- `GET /api/v1/agents/{id}/conversations/{conversation_id}`
