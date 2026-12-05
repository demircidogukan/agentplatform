# Agent Studio — working notes

A studio for drawing conversational agents. A project is a **flow** of boxes (LangGraph) on a canvas;
each Agent box has its own **canvas** of instructions, conditions, tools, glossary terms and context values,
run by the instruction engine (`backend/instruction_engine/`, a LangChain agent middleware).

Details live next to the code:
`backend/README.md` (architecture, boxes, API), `backend/instruction_engine/README.md` (engine),
`frontend/README.md` (screens, files).

## Run and check

```powershell
# backend (backend/)
.venv\Scripts\python -m uvicorn app.main:app --port 8000
.venv\Scripts\python -m mcp_servers.bank          # demo MCP server the bank example calls
.venv\Scripts\python -m pytest                    # offline, models are faked
.venv\Scripts\python -m ruff check .

# frontend (frontend/)
npm run dev                                        # http://localhost:5173, proxies /api to :8000
npm run build                                      # the only frontend check there is
```

`BACKEND_URL` points the dev server at another backend port. `AGENT_STUDIO_DATA` points the backend at
another data folder; use a copy of `backend/data` when trying anything that writes.

## Rules

- **API contracts don't change silently.** `/api/v1/agents/{id}/chat` (JSON and its SSE events
  `start node token message tool trace done error`) is what callers outside the studio use, and the
  `/api/projects` shapes are what saved projects look like. Adding a field is fine; renaming, removing or changing one needs a decision first.
- **Old saved projects must keep loading.** Box settings are `Loose` (unknown keys are kept). An upgrade of
  saved data goes in `app/migrations.py` and nowhere else, with a test in `tests/test_migrations.py`.
- **API keys never leave the backend:** `data/secrets/` is write-only from the API, exports leave keys out.
- **`_`-prefixed node data is view-only** (issues, the last test turn…); `studio/document.js` strips it
  before saving.
- **Local only for now.** uvicorn and Vite bind to localhost and CORS allows only localhost. Don't bind
  `0.0.0.0` before the security step (S1/S2 in `REFACTOR_REPORT.md`) is done.
- Don't claim a check passed unless it ran. Browser checks run against a data copy; never press Save on
  real data.

## Adding a box type

A box type is one folder on each side, found automatically: no registry to edit.

| | flow box (on the project's flow) | canvas box (inside an Agent) |
|---|---|---|
| backend | `backend/app/nodes/flow/<type>/` | `backend/app/nodes/canvas/<type>/` |
| frontend | `frontend/src/nodes/flow/<type>/index.jsx` | `frontend/src/nodes/canvas/<type>/index.jsx` |

1. **Backend** `node.py` (plus an empty `__init__.py`):
   - a settings model `class XData(Loose)` with defaults;
   - a `FlowNode` subclass (`type`, `Data`, `compile` → `GraphPart`, `validate`) or a `CanvasBox` subclass
     (`type`, `Data`, `contribute`, `validate`); see `app/nodes/base.py`;
   - `NODE = XNode()` at the bottom.
   - Flow rules are attributes, not code elsewhere: `speaks = "<name>"` if it talks to the user,
     `ends_turn = "<name>"` if only the Response block may follow it in an interactive project.
2. **Frontend** `index.jsx` default-exports `{ ...def, Box, Editor }`:
   - `type` (the same string as the backend), `order` (palette place), `label`, `icon`, `color`, `dots`,
     `hint`, `help`, `data()` (a new box's settings; field names match the backend `Data`);
   - `Box` built on `Shell` from `../../shared.jsx`, `Editor` built from `src/editors/widgets.jsx`;
   - the same flow rules as `speaks: true` / `endsTurn: true`; canvas boxes add `scope()`.
3. **Connections inside an agent** are the one place still keyed by type: a canvas box that connects to
   others needs its meaning in both `edge_meaning` (`app/nodes/flow/agent/canvas.py`) and
   `agentEdgeMeaning` (`frontend/src/nodes/edges.jsx`).
4. **Tests:** at least a validate and a compile case in `backend/tests/test_validate_compile.py`.
5. **Words:** the box table in `backend/README.md`, and the box list in `DIAGNOSIS_PROMPT`
   (`app/testing.py`) that tells the test-failure diagnosis what a project looks like.

Removing a type = deleting both folders. Saved projects that still use it then fail validation
("Unknown box type"); add a migration if they should be upgraded instead.
