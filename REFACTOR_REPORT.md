# Refactoring Report — Phase 1 (Discovery) & Phase 2 (Audit) + Roadmap

Scope: all tracked files (79 files, ~14.8k lines excl. lockfile). No source file was modified.
Baseline checks actually run: `import app.main` ✅, `npm run build` ✅ (one Rolldown "module level directive" warning).
Not available: no tests, no linter, no type checker (pytest / ruff / eslint are not installed or configured).

---

## 1. Current architecture

```
frontend/ (Vite + React 19 + React Flow)     ──/api proxy──▶  backend/app (FastAPI)
  App.jsx (Studio shell, 542 lines)                              main.py        all HTTP routes (447 lines)
  Editors.jsx (25 box editors, 815 lines)                        schema.py      project document + typed box data + legacy upgrades
  nodes.jsx, AgentBuilder.jsx, Chat.jsx, Tests.jsx …             storage.py     JSON files under data/
                                                                 compiler/      project → LangGraph StateGraph
                                                                   build.py       flow boxes → graph nodes
                                                                   agent_canvas.py agent canvas → engine inputs
                                                                   tools.py       mock/http/python/mcp/knowledge tools
                                                                   validate.py    issues per box
                                                                 runtime/
                                                                   models.py      model profiles → ChatOpenAI / engine routes
                                                                   runner.py      one turn → event stream (SSE)
                                                                 conversations.py request log (sqlite) around runner
                                                                 testing.py     scenario tests (LLM customer + judge)
                                                                 knowledge.py   Qdrant knowledge bases
                                                                 tool_spec.py   OpenAPI/Markdown from mock tools
                                                                 templating.py  Jinja sandbox (render/evaluate/coerce)
backend/instruction_engine/  LangChain AgentMiddleware: per-turn instruction selection, checks, summaries
backend/mcp_servers/bank.py  demo MCP server
parlant_middleware/          OLDER COPY of the engine (not imported by backend)
```

Request flow: `POST /api/v1/agents/{id}/chat` → `ConversationService.turn` (logs) → `Runtime.turn` → `graph_for` (compile + cache keyed by project `updated_at`, model-file mtime, KB-file mtime) → `graph.astream` → `_translate` → SSE events.
Persistence: project JSON files, `models.json` + `secrets/_models.json`, LangGraph `checkpoints.db` (aiosqlite), `requests.db` (sync sqlite3), `kbs/*.json` + Qdrant, `tests/*.json`, `runtime/<id>/enrichment.json`.

What is good and should be kept: small dependency set, clear compiler/runtime split, sandboxed Jinja, atomic writes in `storage._write`, informative module docstrings, backend README is accurate.

---

## 2. Findings

Priority: **Critical** = correctness/security/reliability · **High** = blocks development · **Medium** = maintainability · **Low** = cleanup.
Risk = risk of making the change.

### 2.1 Correctness & reliability

| # | What is wrong (evidence) | Why it matters | Proposed fix | Prio | Risk |
|---|---|---|---|---|---|
| C1 | Tool-returned instructions are written into the **shared** selector: `selection.py:472` `self.instructions.setdefault("<tool-instruction-N>")`, removed by `forget_tool_instructions()` (`middleware.py:420`). One middleware instance serves every conversation of a project. | Two concurrent conversations see each other's tool instructions; one turn ending deletes the other's mid-turn. IDs `<tool-instruction-1>` collide. | Keep tool-returned instructions on `TurnContext` only; have `_build_request`/`_record` look them up there. | Critical | Low–Med (engine core, needs tests first) |
| C2 | `_turns[turn_id]` and `_tools_prepared` are only cleaned in `aafter_agent` (`middleware.py:138, 418`). If a turn raises (model/tool error, cancelled stream), the entry is never removed. | Unbounded memory growth in a long-running server; full message lists are retained. | Clean up in a `finally` around the agent invoke (in `build.py` agent `run`) or bound the dict (TTL). | Critical | Low |
| C3 | Every compile creates new `LLMClient`s, each with its own `httpx.AsyncClient` (`llm_client.py:72`); `Runtime.forget()` / cache-key change drops graphs without `aclose()` (`runner.py:87`). Every project save recompiles. | Leaked sockets/file handles; "Unclosed client" warnings; eventually connection exhaustion. | Track clients created per compile and close them when a graph is replaced, or share one `httpx.AsyncClient` per process. | Critical | Low |
| C4 | `asyncio.create_task(self._run(run))` without keeping a reference (`testing.py:318`). | Per Python docs, un-referenced tasks can be garbage-collected mid-run → test runs silently stop. | Keep tasks in a set, discard on done. | Critical | Very low |
| C5 | Request log uses sync `sqlite3` inside the async turn (`conversations.py:99` in `finally`, `:142`, `:148`); `with sqlite3.connect() as con` commits but **never closes** the connection; schema script runs on every connect (`:36-41`). | Blocks the event loop on every turn (stalls all streams); connection/handle leak. | One module-level connection (or open/close explicitly), schema once at startup, run writes via `asyncio.to_thread`. | High | Low |
| C6 | Non-atomic read-modify-write JSON without locking: KB metadata (`knowledge.py:139`), test runs (`testing.py:300-305`), suites (`:90`), enrichment cache (`stages.py:107`). Only `storage._write` is atomic. | Concurrent requests or parallel scenarios can lose updates or leave a truncated file. | Route all JSON writes through `storage._write` + a per-path `threading.Lock`. | High | Low |
| C7 | All agent boxes of a project share `runtime/<id>/enrichment.json` (`build.py:153`) but each writes only its own cache dict (`stages.py:105-107`). | Agents overwrite each other's cache → enrichment LLM calls repeated after every restart (cost, latency). | Merge on write (re-read + update) or one file per agent box. | Medium | Very low |
| C8 | Deleting a project leaves its conversations in `checkpoints.db` and `runtime/<id>/`; cleanup errors are swallowed (`main.py:105-115`). | Disk grows forever (checkpoints.db is already ~6 MB); a re-created project with the same id inherits old threads. | Delete threads with prefix `<id>:` and the runtime dir; log cleanup failures. | Medium | Low |
| C9 | `GET /conversations/{cid}` catches only `CompileError` (`main.py:328-331`); a `ModelError` (removed model, missing key) becomes a 500. `Runtime._locks` grows one entry per conversation forever (`runner.py:144`). | Wrong status codes; slow leak. | Catch `ModelError`; drop the lock when released. | Low | Very low |

### 2.2 Security (severity depends on how the app is deployed)

| # | Evidence | Why | Proposal | Prio |
|---|---|---|---|---|
| S1 | No authentication on any route. `POST /api/tools/python/try` runs arbitrary Python (`tools.py:138`); `POST /api/mcp/tools` with `transport: "stdio"` launches an arbitrary command (`tools.py:172-180`); HTTP tools can reach any URL (SSRF). | Anyone who can reach the port has remote code execution. Fine for a local single-user studio (uvicorn binds 127.0.0.1 by default); critical if ever exposed. | Decide the deployment model (see open questions). Minimum: document "localhost only"; optionally an API token and an env flag to disable python/stdio. | Critical if deployed, Low if local-only |
| S2 | `knowledge.py`, `testing.py`, `conversations.py` build paths from `project_id`/`kb_id` without `storage._check` (e.g. `DELETE /kbs/{kb_id}` doesn't validate the project). | Weak input validation on file paths (limited to `.json` names). | Validate ids in one place (`storage._check`). | Low |

### 2.3 Architecture & coupling

| # | What is wrong | Why it matters | Proposal | Prio | Risk |
|---|---|---|---|---|---|
| A1 | **Two copies of the engine.** `parlant_middleware/parlant_mw` is an older, renamed-away version of `backend/instruction_engine` (`middleware.py` differs by ~500 lines; not imported anywhere). The only pipeline document (`PARLANT_PIPELINE.md`, Turkish) lives in the dead copy, while `instruction_engine/__init__.py` points to a `README.md` that doesn't exist. | An agent searching for "middleware", "prompts", "stages" finds two of each and may edit the wrong one; doubles search/context cost. | After approval: delete `parlant_middleware/` (git history keeps it). Write a short English `instruction_engine/README.md` describing the current pipeline. | High | Low (nothing imports it) |
| A2 | `main.py` is one 447-line file for 8 areas (projects, models, KBs, tools, chat, API page, request log, tests) with business rules inside handlers (e.g. `run_tests` preconditions `:416-431`, non-stream reply assembly `:315-323`, `api_info`). | Every API change loads the whole file; logic isn't reusable/testable. | Split into `app/api/<area>.py` `APIRouter`s; move handler logic into the existing service modules. URLs and payloads unchanged. | High | Low |
| A3 | Legacy upgrades are spread over 5 places: 4 validators in `schema.py:90-152`, `storage.migrate_project_models`, `knowledge.list_kbs` defaults, `EngineModels.batch_relevance`, `validate.py:140` (`send_to_chat`). | Hard to know what shape a project really has; upgrades run on every load. | One `app/migrations.py` applied on load (same behaviour), each step documented and testable. | Medium | Low–Med |
| A4 | Data paths are defined in 4 modules at import time (`storage.DATA`, `conversations.DB`, `testing.TESTS_DIR`, `knowledge.KB_DIR`). | Overriding `AGENT_STUDIO_DATA` after import or in tests is fragile. | All paths in `storage.py`. | Low | Very low |
| A5 | Duplicated infrastructure: two `ChatOpenAI` factories (`runtime/models.py:121`, `llm_client.py:89`); two embedding clients (sync `knowledge.embed` with raw `httpx.post` vs async `LLMClient.embed`); `Models()` re-reads JSON files on every validate/compile/search. | Behaviour drift (e.g. `provider` routing exists in one only); extra I/O. | Use one factory and one embedding path; pass a `Models` snapshot through. | Medium | Low |
| A6 | Backend reaches into engine internals: `instruction_engine.middleware.merge_dicts`, `.prompts.text_of`, `.config.OPENROUTER_URL`, `.llm_client.LLMClient`, `.definitions.Similarity`. | The engine has no stable public surface; changes inside it break the app. | Export these from `instruction_engine/__init__.py` and import only from there. | Low | Very low |
| A7 | Rules duplicated between frontend and backend with no shared source: edge meanings (`nodes.jsx agentEdgeMeaning` ↔ `agent_canvas.edge_meaning`), allowed flow edges (`flowEdgeAllowed` ↔ `validate._shape_issues`), Decisions-API detection (`Editors.jsx:120` ↔ `schema.decisions_api`), `ENGINE_ROLES` (`Editors.jsx:268`, although the backend already returns `roles` from `/api/models`), condition rows ↔ Jinja (`logic.js` ↔ `templating.py`). | A rule change must be found and made twice; silent drift. | Use the server-provided lists where they already exist; add "keep in sync with X" pointers + backend tests for the rest. No shared-code framework. | Medium | Low |
| A8 | The event protocol (engine `events.emit` names → `runner._translate` → `conversations` (matches `"selection.resolved"`) → `Trace.jsx`/`Chat.jsx`) is string-typed and documented only partly (runner docstring). | Renaming an event in the engine silently breaks the request log/UI. | Document the full event list in one place (engine README), add a test that the runner translates known events. | Medium | Very low |

### 2.4 High-complexity modules

| File | Lines | Issue | Proposal |
|---|---|---|---|
| `frontend/src/Editors.jsx` | 815 | 25 editors + shared widgets (JText caret logic, ModelSelect, Conditions…) in one file. | `editors/` folder: `widgets.jsx`, `flow/*.jsx`, `agent/*.jsx`, `tool/*.jsx`; keep `NodeEditor` entry. |
| `frontend/src/App.jsx` | 542 | `Studio` component ≈425 lines, 17 `useState`, project load/save/layout/connection rules/toasts mixed. | Extract hooks (`useProject`, `useCatalog`) and the connection rules; no behaviour change. |
| `backend/instruction_engine/selection.py` | 498 | Large but cohesive; complexity is inherent. | Leave as is after C1; add tests. |
| `backend/app/testing.py` | 471 | ~110 lines are prompt strings; storage + runner + judging in one module. | Move prompts to `testing_prompts.py` only if it is touched anyway. Low priority. |
| `backend/app/main.py` | 447 | See A2. | Split routers. |
| `backend/app/compiler/build.py` | 431 | `router_node` handles 4 modes in one closure (~80 lines). | Optional: one helper per mode. Low priority. |

### 2.5 Testing

- **Zero tests** in the repo; no pytest/ruff/eslint configured. Every refactor above is currently unprotected.
- Much of the critical logic is pure and testable without any LLM: `templating` (render/evaluate/coerce), `compiler/state.apply_updates`, `validate`, `agent_canvas.build_behavior`, `FlowBuilder.build` graph shape, `tool_spec`, `knowledge.parse_file/build_filter`, `testing._check`, `runner._translate`.
- End-to-end turns are testable offline: `examples/bank_support.json` uses mock tools + rule routers; with a LangChain fake chat model the whole `Runtime.turn` path can run without network.

### 2.6 Agent-friendliness & token efficiency

| Problem | Evidence | Fix |
|---|---|---|
| No entry-point doc | No root README, no `AGENTS.md`/`CLAUDE.md`. Knowledge is spread across 3 READMEs + module docstrings. | One concise root `AGENTS.md`: layout, run/validate commands, invariants ("don't change API contracts", event protocol, data dir), where to add a box type. |
| Dead/duplicate code dominates search | `parlant_middleware/` (~1.9k lines) mirrors the live engine (A1). | Remove after approval. |
| Stale docs | `frontend/README.md` lists an "End" box (now "Response") and omits Tests/Requests/ApiDocs/Knowledge/AgentBuilder files; engine README missing. | Update in the doc step. |
| "Add a new box type" touches ~8 files with no checklist | `schema.FLOW_NODE_TYPES`, `build.factories`, `validate`, `nodes.jsx FLOW_DEFS/nodeTypes`, `Editors.EDITORS`, `flowEdgeAllowed`, `testing.DIAGNOSIS_PROMPT` text, README table. | A short checklist in `AGENTS.md` (cheaper than an abstraction). |
| Oversized files | Editors.jsx, App.jsx, main.py (2.4). | Split along existing seams. |

### 2.7 Dependencies

- Backend: every listed package is used (`pyyaml` only for the YAML export, `aiosqlite` for the checkpointer). Only lower bounds, **no lockfile** → installs aren't reproducible. Proposal: generate a lock (`uv pip compile`) — no upgrades.
- `parlant_middleware/requirements.txt` duplicates backend deps (goes away with A1).
- Frontend: 4 runtime deps, minimal; fine. No dev tooling (lint/test).
- No dependency upgrades are proposed.

### 2.8 Scalability notes (not urgent for a single-user studio)

- Compiled graphs, LLM clients and embedding caches live per process (`Runtime._compiled`); multiple workers would each compile and cache separately; per-conversation locks are in-process only. Fine for one process; document it.
- `knowledge.search` / `import_records` create a new Qdrant client per call and embed synchronously (run in threads); acceptable now.
- Jinja templates are re-parsed on every `render`/`evaluate`; cheap enough, an `lru_cache` on compile is a trivial win if profiling shows it.

---

## 3. Roadmap (Phase 3 — ordered, each step small and independently verifiable)

| Step | Change | Files | Validation |
|---|---|---|---|
| 0 | **Safety net.** Add dev-only `pytest` (+ `ruff` lint-only, no reformat) config; characterization tests for templating, apply_updates, validate, build_behavior, graph shape, tool_spec, runner `_translate`; one offline end-to-end turn on the bank example with a fake chat model. | `backend/tests/`, `backend/requirements-dev.txt`, `pyproject.toml` | tests pass on current code |
| 1 | **Critical fixes** C1–C4 (one commit each). | `instruction_engine/selection.py`, `middleware.py`, `compiler/build.py`, `runtime/runner.py`, `runtime/models.py`, `testing.py` | new regression tests (concurrent turns, failing turn, recompile closes clients) |
| 2 | **I/O reliability** C5–C9: sqlite connection + thread offload, atomic/locked JSON writes, enrichment cache merge, project delete cleanup, status codes. | `conversations.py`, `knowledge.py`, `testing.py`, `stages.py`, `storage.py`, `main.py` | tests + manual chat via preview |
| 3 | **Remove legacy engine** (needs your OK) and write `instruction_engine/README.md` (pipeline + event list, English, short). | `parlant_middleware/`, `instruction_engine/` | backend import + tests |
| 4 | **Split `main.py`** into routers; move handler logic into services. URLs and payloads unchanged. | `app/main.py`, `app/api/*.py` | tests + an API smoke test against every route |
| 5 | **Consolidation**: migrations in one module (A3), data paths in storage (A4), one chat-model factory / embedding path (A5), engine public exports (A6). | `schema.py`, `storage.py`, `knowledge.py`, `runtime/models.py`, `instruction_engine/__init__.py` | tests incl. loading old-format project fixtures |
| 5b | **One folder per box type** (requested): `backend/app/nodes/<type>/` and `frontend/src/nodes/<type>/`, each type built on a shared base; a registry replaces the per-type branches in `schema`, `build`, `validate`, `agent_canvas`, `nodes.jsx` and `Editors.jsx`. Project file format and API unchanged. A file plan comes first for approval. | `app/nodes/`, `src/nodes/` | tests + route/OpenAPI diff + loading every real project with old and new code |
| 6 | **Frontend**: split `Editors.jsx`, extract hooks from `App.jsx`, use server-provided roles (A7). | `frontend/src/**` | `npm run build` + preview check of each editor |
| 7 | **Docs**: root `AGENTS.md` (incl. add-a-box checklist), refresh `frontend/README.md`, keep backend README as the architecture doc (no separate ARCHITECTURE.md unless you want one). | docs only | review |
| 8 | **Security hardening** per your deployment answer (S1, S2). | `main.py`, `compiler/tools.py`, `storage.py` | tests |

Explicitly **not** proposed: rewrites, TypeScript migration, new frameworks, a frontend/backend shared-schema generator, splitting `selection.py`, dependency upgrades.

---

## 3a. Progress

**Steps 0–2 done** (not committed).

- Step 0: `backend/tests/` (58 tests, offline: fake chat model + fake engine client in `conftest.py`), `pyproject.toml` (pytest, ruff lint-only), `requirements-dev.txt`. Run: `.venv\Scripts\python -m pytest` and `.venv\Scripts\python -m ruff check .`
- Step 1: C1–C4 fixed. C2 uses a TTL (`Settings.turn_ttl_seconds`, 1 h): turns that never reach `aafter_agent` are dropped when the next turn starts. C3: one shared `httpx` pool per event loop, so `LLMClient.aclose()` is now a no-op.
- Step 2: C5–C9 fixed. Deviation: the request-log write still runs synchronously when the turn ends (one small INSERT on a single WAL connection). Moving it to a thread would risk losing the log row when a stream is cancelled.
- Every new regression test was checked to fail on the original code.
- Step 3: `parlant_middleware/` deleted (nothing imported it; history stays in git). `backend/instruction_engine/README.md` written: files, one turn step by step, state keys, failure policy.
- Step 4: `main.py` (455 lines) split into `app/api/` (one `APIRouter` per area + `deps.py`); `main.py` keeps only setup (50 lines). Verified: the same 30 routes (method, path, name) and a byte-identical OpenAPI schema before and after; tests pass; read-only GET smoke test of every area against real data, no server errors. Deviation: handler logic was **not** moved into service modules (pure move, no behaviour change); that can be a later, separate step if wanted.

- Between Steps 4 and 5 (outside this roadmap): per-turn tool gates landed (`3193e84`), together with the engine package-root exports (A6) and a retried atomic replace for Windows ("Access denied" while another process has the file open). Instruction→tool edges keep meaning "uses" (`ac4b6c0`).
- Step 5:
  - A3: every upgrade of old saved data is in `app/migrations.py` (project box upgrades, the per-project model list move, knowledge-base fields), with an index of old fields still read in place. 8 tests in `tests/test_migrations.py` were written first and passed on the old code; all 6 real projects and examples load to identical documents with the old and new code.
  - A4: all data paths are defined in `storage.py`.
  - A5: one `build_chat_model` (engine) replaces the two `ChatOpenAI` factories; each caller keeps its exact options (app: `stream_usage`; engine: OpenRouter `provider`), pinned by a test. The embedding paths were unified afterwards (`2a52c8e`): knowledge bases are async and embed through the engine's `LLMClient`. That also fixed a key leak: a model with its own `base_url` and no key was sent the OpenRouter key (test written first, failed on the old code).
  - A6: done earlier (see above).
- Step 5b (one folder per box type):
  - Backend (`d984be7`): `app/nodes/flow/<type>/` and `app/nodes/canvas/<type>/` on `nodes/base.py`, found by a registry; `build.py`, `validate.py` and `schema.py` no longer branch per type; `compiler/agent_canvas.py` and `compiler/tools.py` moved into the agent and tool folders. Verified: tests pass, ruff clean, the OpenAPI schema is byte-identical, and validate issues, compiled graphs and agent behaviour are identical for every real project plus 1,647 mutated variants (old vs new code).
  - Frontend: `nodes.jsx` and `Editors.jsx` split into `src/nodes/flow|canvas/<type>/index.jsx` (def, Box, Editor; a registry by `import.meta.glob` keeps the palette order through an `order` field), `src/nodes/shared.jsx`, `src/nodes/edges.jsx`, `src/editors/`. Code moved line for line by a script; the only rewrites are the per-type switches (`scopeOf`, the editor's title/help/output rules) becoming def fields. Verified: `npm run build`; an import check of every new file; in the studio, every flow box editor (LLM and Ask the user added in memory, not saved), the tool editor in all four kinds, Tools and Terms tabs, no console errors. Not drawn today, so only build-checked: the canvas boxes' `Box` components and `scopeOf` (the agent view is the list-style AgentBuilder).
- Step 6 (`Editors.jsx` was already split in 5b):
  - A7, engine roles: `GET/PUT /api/models` gain one field, `role_rules` (`{role: {kinds, decisions_api}}`), from the same `ROLE_KINDS` / new `DECISIONS_API_ROLES` the validator uses (the inline `role == "relevance"` is now that constant). The agent editor lists the roles the server sends and takes each one's model kinds from there; only titles and hints stay in the frontend. Additive API change, no existing field changed; pinned in `tests/test_api.py`. The other A7 duplicates (edge meanings, allowed flow edges, Decisions-API detection, condition rows ↔ Jinja) keep their "mirrors …" pointers.
  - `App.jsx` 544 → 292 lines, code moved verbatim into `src/studio/`: `document.js` (project document ↔ canvas, what is saved, layout on open), `useCanvasEditing.js` (changesets, connections, drops, box edits), `useCanvasView.js` (what React Flow draws), `files.js` (JSON export/import), `NewProjectModal.jsx`. Project open/save and the panels stay in `Studio`.
  - Verified: tests pass (incl. the new `role_rules` check), ruff clean, `npm run build`, a name check of every moved file; in the studio against a backend running this code: the flow draws (boxes, connections, Response bar), the agent editor shows the same six roles with the same model choices as before, a dropped box is added, selected and removed again, agent canvas in and out, no console or server errors. Nothing was saved. Not exercised: JSON export/import (download and file dialogs).
- Revised plan after Step 6 (agreed in chat): A flow rules from box properties, F undo/redo, C export/import check, D localhost check, B = Step 7 docs, E merging the branch (the user's call).
  - Other session's pending work committed as is (`48ff2f2`: tools choose their progress message, "consequential" removed, minimap removed); tests, ruff and build passed first.
  - A (`93191d5`): which flow boxes talk to a user and which end the turn is a property of the box (`speaks` / `ends_turn` backend, `speaks` / `endsTurn` frontend); `validate.py`, `flowEdgeAllowed`, the palette and the drop auto-connect read it. Same rules and messages; a new test passes on the old and the new validator.
  - F (`b348ad8`): undo/redo (`studio/useHistory.js`). Verified in the studio on a data copy: drop → Ctrl+Z → gone → Ctrl+Y → back; a drag is one step; a burst of typing in a box's title is one step; no console or server errors.
  - C: export and import exercised on a data copy (`AGENT_STUDIO_DATA`): the exported file has the project's 8 boxes and 9 connections and no key; importing it creates an identical project. Real data untouched.
  - D: uvicorn and Vite bind to localhost by default and CORS allows only localhost origins; nothing to change while local. Written into `AGENTS.md`.
  - Step 7: root `AGENTS.md` (run/check commands, rules, add-a-box checklist), `frontend/README.md` refreshed.
  - `DIAGNOSIS_PROMPT` in `app/testing.py` listed old box names (`message`, `end`; no `replies`, `response`); fixed on approval, with a test (failing on the old text) that every box type is named.

## 4. Decisions

1. **`parlant_middleware/`** — decided: delete. Done.
2. **Dev tooling** — `pytest` and `ruff` added as dev-only dependencies. ESLint for the frontend: still open.
3. **Deployment model** — decided: local, single user for now. S1 (security hardening, Step 8) stays low priority; revisit before any network exposure.
4. **Scope** — Steps 0–7 done; Step 8 (security) waits until the app leaves localhost.
