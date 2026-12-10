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
- **Agent box**: a wheel of what one message goes through. Think (the model) is the hub in the middle;
  Select → Think ⇄ Tools reads left to right, Think → Reply goes down, every arrow leaving a part from its
  middle. Prompt (top) and Select (left) are one piece in two colours: Select picks from the Prompt's
  sections. Dots: the message comes in on top of Prompt, the answer leaves under Reply, and leaving early
  goes out sideways from Select.
  The test chat lights the part working now (`turnRecord.js` keeps each agent's `phase`, `step` and `tool`:
  Think shows its step, Tools the tool running) and the arrow it came along; the parts the turn went
  through stay half lit. A click opens only that part (`data-part`, read in `App.jsx`): Prompt and Tools
  open their list (`AgentBuilder` with `part`); Select, Think and Reply select the box with only their
  settings in the editor (`ctx.agentFocus`); the name shows them all. Select's settings hold the exit
  conditions (none at first, "+ Add": a name and "section picked N times" or a hand-written expression, kept
  in `data.exits`). When one holds the agent does not answer: `state.exit` gets its name and the flow takes
  the one connection from the Select dot (a new one replaces the old), usually to a Router on `state.exit`.
- **Agent canvas**: the Prompt or Tools slice of an Agent box opens that list. Instruction, Condition, Tool (mock, HTTP,
  Python, MCP or knowledge search). Instruction → instruction connections have a
  kind (after / triggers / blocks / overrides) picked on the connection label.
- **Editor panel**: click a box. Condition rows compile to the Jinja the backend evaluates (`src/logic.js`).
- **Tests**: scenario tests.
- **Test chat**: saves unsaved edits, streams the turn over SSE, shows tool calls, route choices, variable
  changes and the engine trace, and lights up on the canvas the boxes that ran (flow) or applied (agent).
  “📤 What was sent” under a turn shows each agent model call as it went: system prompt, messages, tools.
- **Phone call voice** (an Agent box → the Reply part): how a phone call listens and speaks while that agent
  talks: speech-to-text model and language, speed, barge-in, turn ending, keeping only the caller's voice.
  Voice is on phone calls only (`backend/README.md`); the test chat is text.
- **Prompt preview** (inside an agent, “👁 Preview prompt” on the Prompt panel): type a message, tick conditions and read the
  prompt the agent would send. No model is called: only “Word mentioned” is checked from the message.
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
src/PromptPreview.jsx, SentView.jsx, Markdown.jsx   prompt preview and “What was sent”
src/ModelsModal.jsx
src/logic.js      condition rows ↔ Jinja, helpers
src/layout.js     dagre auto-layout
src/*.css        base.css: design tokens + shared styles; app.css, pages.css: studio and page styles
```
