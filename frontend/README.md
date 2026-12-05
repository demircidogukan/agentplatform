# Agent Studio frontend

Vite + React 19 + React Flow 13. Talks to the backend in `../backend` through the `/api` proxy.

```powershell
npm install
npm run dev            # http://localhost:5173, backend expected on :8000
$env:BACKEND_URL = "http://127.0.0.1:8001"; npm run dev   # backend on another port
```

## Screens

- **Project list**: the start page; new project, import / export as JSON (keys are never exported).
- **Flow canvas**: State, Agent, LLM call, Router (one connection dot per route + `else`), Set variables,
  Ask the user, Replies, and the Response bar where turns end. Ctrl+Z / Ctrl+Y undo and redo edits.
- **Agent canvas**: double-click an Agent box (or "Open canvas"). Instruction, Condition, Tool (mock, HTTP,
  Python, MCP or knowledge search), Glossary, Context value. Instruction → instruction connections have a
  kind (after / triggers / blocks / overrides) picked on the connection label.
- **Editor panel**: click a box. Condition rows compile to the Jinja the backend evaluates (`src/logic.js`).
- **Tests / API / Requests**: scenario tests, the project's API page, the request log.
- **Test chat**: saves unsaved edits, streams the turn over SSE, shows tool calls, route choices, variable
  changes and the engine trace, and lights up on the canvas the boxes that ran (flow) or applied (agent).
- **Models / Knowledge**: the shared model list (API keys write-only) and the project's knowledge bases.

## Files

```
src/api.js        REST + SSE client
src/nodes/        one folder per box type; adding a type = adding a folder (and its backend twin)
  index.js        registry: FLOW_DEFS / AGENT_DEFS from flow/*/index.jsx and canvas/*/index.jsx
  flow/<type>/    index.jsx: the def (label, icon, new-box data, palette order), Box, Editor
  canvas/<type>/  the same for boxes inside an agent (tool/ has its editor split in several files)
  shared.jsx      Shell, Line, Pretty: what every box on a canvas is made of
  edges.jsx       connection kinds and meanings, the labeled edge
src/editors/      NodeEditor (side panel) + widgets.jsx (Field, JText, ModelSelect, Conditions…)
src/App.jsx       the studio shell: open / save a project, views, panels
src/studio/       what App uses: document.js (saved ↔ shown project), useCanvasEditing, useCanvasView,
                  useHistory (undo / redo), files.js (JSON export / import), NewProjectModal
src/AgentBuilder.jsx  an agent's canvas as an editable list
src/Chat.jsx      test chat
src/ModelsModal.jsx
src/logic.js      condition rows ↔ Jinja, helpers
src/layout.js     dagre auto-layout
src/*.css        base.css: design tokens + shared styles; app.css, pages.css: studio and page styles
```
