# Agent Studio frontend

Vite + React 19 + React Flow 13. Talks to the backend in `../backend` through the `/api` proxy.

```powershell
npm install
npm run dev            # http://localhost:5173, backend expected on :8000
$env:BACKEND_URL = "http://127.0.0.1:8001"; npm run dev   # backend on another port
```

## Screens

- **Flow canvas**: State, Agent, LLM call, Router (one connection dot per route + `else`), End.
- **Agent canvas**: double-click an Agent box (or "Open canvas"). Instruction, Condition, Tool (mock),
  Glossary, Context value. Instruction → instruction connections have a kind (after / triggers / blocks /
  overrides) picked on the connection label.
- **Editor panel**: click a box. Condition rows compile to the Jinja the backend evaluates (`src/logic.js`).
- **Test chat**: saves unsaved edits, streams the turn over SSE, shows tool calls, route choices, variable
  changes and the engine trace, and lights up on the canvas the boxes that ran (flow) or applied (agent).
- **Models**: model profiles saved with the project, API keys saved apart (write-only).

## Files

```
src/api.js        REST + SSE client
src/nodes.jsx     box catalogue, box components, connection meanings
src/Editors.jsx   editor panel per box type
src/Chat.jsx      test chat
src/ModelsModal.jsx
src/logic.js      condition rows ↔ Jinja, helpers
src/layout.js     dagre auto-layout
src/base.css      design tokens + shared styles (from the earlier studio), app.css additions
```
