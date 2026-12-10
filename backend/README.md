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

## Voice (optional)

Voice is on phone calls (below); the test chat is text. Everything runs on this machine (CPU is enough):
`app/voice.py` loads Whisper large-v3-turbo (speech → text; for Turkish ~7% word errors against
faster-whisper-small's ~17%; ~0.4 s a sentence on an RTX 3050, seconds on a CPU; each agent can pick another to
compare: a Turkish large-v3, ~2 s; mihu's turkish-stt-66m-v2 on CPU via sherpa-onnx, ~12% and not open source; small),
EMA Lightning (Turkish text → speech), Smart Turn v3.2 (has the speaker finished? ~16 ms on CPU) and, for an
agent that asks for it, [VoxLock](https://github.com/arbazsiddiqui/voxlock) (keeps only the caller's voice).

```powershell
uv pip install --python .venv -r requirements-voice.txt   # ~1 GB with torch; models download on first use
```

`VOICE_DEVICE` (`auto`: NVIDIA GPU when there is one, see requirements-voice.txt; `cpu` / `cuda` to force),
`VOICE_STT_MODEL`, `VOICE_STT_COMPUTE`, `VOICE_ISOLATE_THREADS` (CPU threads for VoxLock, 1).

Two more speech-to-text options, measured on phone audio (100 FLEURS-TR test clips sent through 8 kHz A-law,
tr-norm-v1 normalizer; Whisper turbo: 12.0% word errors there, 5.8% on the clean clips):

- `stt-balbal`: [balbal-v2-manas](https://huggingface.co/erayyapagci/balbal-v2-manas), 7.8% (clean 5.9%), ~0.25 s
  a sentence on the CPU. Its package needs Python 3.11-3.12, so it runs as its own process that `voice.py` calls
  over HTTP (`VOICE_BALBAL_URL`, default `http://127.0.0.1:8090`). Weights under the balbal Community License 1.1
  (free for small companies, with "Powered by balbal").
  ```powershell
  uv venv --python 3.12 .venv-balbal; uv pip install --python .venv-balbal "balbal[server]"
  .venv-balbal\Scripts\balbal serve --model manas --port 8090   # ~1.1 GB download on first start
  ```
- `stt-bitig`: [bitig-large-v1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0), a Turkish Whisper
  large-v3 (Apache-2.0), 6.8% (clean 4.2%), but ~4 s a sentence on a 6 GB GPU that also holds the other models.

### Phone calls

`app/phone/` answers a phone number with a flow, using the same voice models. The number is a SIP account
at a provider (tried with Verimor: Ses Hizmeti → Gelen Çağrı Yönetimi → *Register Bilgisine*, so calls to
the number go to whoever registered the account). The backend registers it itself over UDP, from this
machine's network card to the provider: nothing has to be opened on the router, and SIP from any other
address is dropped. Settings are `data/secrets/phone.json` (never sent to the browser):

```json
{"enabled": true, "server": "sip.verimor.com.tr", "username": "90850…", "password": "…",
 "project": "<project id>", "stt_model": "stt"}
```

To try calls without a number, `{"enabled": true, "mode": "direct", "project": "<project id>"}`: no
provider, the backend listens on port 5060 of the home network card, accepts any REGISTER and answers calls,
but only from private (home network) addresses. A free SIP app on a phone on the same Wi-Fi (Linphone,
UDP, domain = this PC's address) then calls `agent`.

With `enabled` the account is registered at start-up; after editing the file `POST /api/phone/start`
reads it again (`/stop` unregisters). `GET /api/phone` shows the registration, the call in progress and the
last ten calls (what was heard and said) — never the password. One call at a time (a second caller hears
busy). In a call the backend does voice activity on 20 ms G.711 frames, Smart Turn at each short pause (a
longest pause ends the turn whatever it says), Whisper, the flow's turn (request log source `phone`), the
reply sentence by sentence through TTS at 8 kHz, and barge-in (speaking over the reply pauses it, words
stop it and the flow is told what was heard; a turn still running is cancelled unless one of its tools is
running). A call ends after 20 minutes. No other software (Asterisk, a softphone) is needed; a SIP trunk
to a server with a fixed address is the way to more calls at once. `GET /api/phone` also lists each voice
model's state under `models`.

**Per agent** (an Agent box → Reply → *Phone call voice*; saved as the box's `data.voice`, `VoiceSettings` in
`app/schema.py`), from the moment that agent speaks: the speech-to-text model (or the one in `phone.json`) and
the caller's language, the speed of the reply, barge-in on or off, Smart Turn or a fixed pause that ends a
turn, and keeping only the caller's voice.

**Keeping only the caller's voice** (off by default): VoxLock (Apache-2.0; int8, ~74 MB downloaded on first
use; CPU, by its author about 0.8 of a core) takes 3 s of what the caller really said as the voice to keep,
then runs a little behind the line. Until then, and if it fails or cannot keep up, the call goes on with the
plain audio. It was trained on English, and on a phone line it is not sure: what it did with Turkish
recordings is written at the top of `app/phone/isolate.py`.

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
    projects.py       CRUD, validate, prompt preview
    models.py         shared model list + keys
    knowledge.py      knowledge bases (Qdrant)
    tools.py          MCP discovery, trying a Python tool
    chat.py           /api/v1/agents/{id}/chat (JSON or SSE) + conversation history
    scenarios.py      scenario test suite + runs
    phone.py          phone status, start/stop
  phone/              phone calls: sip.py (SIP account, G.711 over RTP), call.py (a call's conversation),
                      isolate.py (keeping only the caller's voice)
  migrations.py       every upgrade of old saved data (projects, model list, knowledge bases)
  schema.py           project document: flow canvas, model profiles, shared value types
  templating.py       Jinja (state, args, today…; normalize, digits, add_days, to_date)
  voice.py            the voice models (optional; requirements-voice.txt)
  preview.py          prompt preview: what an Agent box would send, without replying
  nodes/              one folder per box type; adding a type = adding a folder
    base.py           FlowNode / CanvasBox base classes, shared helpers
    __init__.py       registry: finds flow/<type>/node.py and canvas/<type>/node.py (each exports NODE)
    flow/<type>/      flow boxes: state, agent, llm, router, set_state, human_input, replies, response
                      node.py = settings (Data), graph part (compile), checks (validate)
      agent/canvas.py an Agent box's canvas → Instructions, Links, tools
    canvas/<type>/    boxes inside an agent: instruction, condition, tool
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
| `agent` | tool-using agent with its own canvas of instructions | after answering: the Response block; from its Select dot (one connection): where it goes when one of its exit conditions (`data.exits`) holds, before it answers |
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

### Leaving an agent before it answers

`state.sections` is a built-in variable: `{section title: times selected}` over the conversation. The engine
adds one each time a section (an instruction with a `then` or tools) is picked for a message, once per message;
a section kept open for the whole conversation counts only when it is triggered.

An Agent's exit conditions are `data.exits`: `[{id, name, when}]`, none by default (the studio adds them in
Select's settings and writes `when` as `(state.sections or {}).get("<title>", 0) >= N` for "section picked N
times"; any Jinja expression works). Right after selection, before the model is asked, they are checked in
order. The first that holds ends the agent's run with nothing said (trace `stage` event `exit` with its name),
writes its name to the built-in `state.exit` and the flow goes along the one connection from the **Select**
dot (`sourceHandle: "select"`, any box but another agent): typically a Router that chooses by `state.exit`, or
straight to a fixed reply. When the agent answers, `state.exit` is `""`. The conditions only say *when*; what is
said next is up to the boxes after the dot. Its reply dot still goes only to the Response block.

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
  embedding) are picked from the shared model list. There are no built-in fallbacks;
  an empty role is a validation error. Either kind of model for relevance (a Decisions model, or an LLM) judges all
  instructions of a turn in one request.
- `agent` history: once it passes ~32k tokens, LangChain's `SummarizationMiddleware` with our prompt (the summarizer
  model) replaces the older messages with one summary message at the start of the conversation
  (`app/nodes/flow/agent/summary.py`). It is part of the shared history, so every agent sees it; the chat
  and the API leave it out.
- `agent` "Conversation history" (`history`): `shared` (default) reads the conversation as the user sees it,
  every box's messages included. `own` reads only the turns that agent answered: each turn adds the user's
  message to its own history (kept in its session, summarized on its own), and only what it says goes into
  the conversation.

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

`instruction` (when / then, `keep_open` / `keep_turns`), `condition` (expression in code, AI-judged, `mention`: the message contains one of its words, or similarity),
`tool` (mock). Edges: instruction–tool = uses; condition→instruction = required (only while it holds), or with `data.role: "trigger"` one of its triggers
(any one opens it; the instruction's `when` is a trigger too);
instruction→instruction = `data.kind` of `triggers` / `requires` (default) / `blocks` / `overrides`.

## Names (Parlant → here)

| Parlant | instruction_engine |
|---|---|
| guideline / rule (condition, content) | `Instruction` (`when`, `then`) |
| rank / Jev decision | relevance check (per instruction / batch) |
| discovered set | kept-open triggers (`keep_open`) |
| entailment / dependency / exclusion / priority | `triggers` / `requires` / `blocks` / `overrides` |
| preamble | a tool's own `progress_text` (the model never writes one) |
| compaction | LangChain `SummarizationMiddleware` (added by the Agent box) |

## API

- `GET/POST /api/projects`, `GET/PUT/DELETE /api/projects/{id}` (PUT returns validation issues)
- `POST /api/projects/{id}/validate`, `GET/PUT /api/projects/{id}/secrets` (keys are write-only)
- `POST /api/v1/agents/{id}/chat` `{conversation_id?, message?, state?, trace_id?, stream?}`:
  no `conversation_id` starts one (no message = the flow speaks first). `stream: true` → Server-Sent Events:
  `start`, `node`, `token`, `message`, `tool`, `trace`, `done`, `error` (see `app/runtime/runner.py`).
  `interrupted?: {heard, node?}` (voice barge-in): the user spoke over the last reply and heard only `heard`.
  Before this message, that reply is cut to `heard` and marked for the model (later replies of its turn are
  dropped; nothing heard drops it; a reply never saved, because its turn was cancelled, is added as heard).
  History shows it with `interrupted: true`. A turn is cancelled by closing its stream; the conversation then
  answers "still answering" for a moment until the cancelled turn lets go of it.
- `POST /api/projects/{id}/agents/{box}/preview` `{project?, message, state?, assume?}`: the prompt an
  Agent box would send (`app/preview.py`). No model is called: variable and word checks run in code, AI and
  similarity checks are false unless `assume` (`{box id: true/false}`) says otherwise. Nothing is stored.
- Test chat turns (`X-Source: studio`) also stream a `trace` event `sent` per agent model call (`system`,
  `messages`, `tools`). Other callers don't get it, and it is not written to the request log.
- `GET /api/v1/agents/{id}/conversations/{conversation_id}`
