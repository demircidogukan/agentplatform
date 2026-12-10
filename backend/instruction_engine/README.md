# instruction_engine

A LangChain `AgentMiddleware` (`InstructionMiddleware`) that, on every turn of an
agent, decides which business instructions apply and which tools to offer.
It checks only what an instruction declares: there is no hidden pre-filtering.

## When is an instruction in play

- **Required**: everything it `requires` (conditions, a parent section) must be in play.
  If not, it is out, whatever else holds.
- **Triggers**: its own `when` (judged by the AI) and the instructions in `any_of`.
  One is enough. With no triggers it is open by itself.
- **`keep_open`**: after a trigger held, it stays open for that message only (`0`),
  for N more user messages, or for the rest of the conversation (`None`). A failed
  requirement forgets it.

The app uses it in `app/compiler/build.py` (one middleware per Agent node) and
`app/nodes/flow/agent/canvas.py` (turns the canvas into `Instruction` and `Link`
objects). The package does not import `app`.

## Files

| File | What it holds |
|---|---|
| `definitions.py` | Data types: `Instruction` ("when X, then Y"), `Link` (triggers / requires / blocks / overrides), `Similarity`, `Evaluation`. |
| `config.py` | `ModelRoutes` (which model each pipeline stage uses), `Settings` (thresholds). |
| `middleware.py` | `InstructionMiddleware`: the agent hooks below, prompt assembly, the tools' own messages before they run. |
| `selection.py` | `InstructionSelector` and `TurnContext`: checking instructions, resolving what is in play, choosing tools. |
| `prompts.py` | Every prompt text and conversation rendering. |
| `llm_client.py` | `LLMClient`: structured JSON calls, embeddings and the batch "decide" call on an OpenAI-compatible endpoint (OpenRouter by default). Uses one shared HTTP pool per event loop. |
| `events.py` | `emit()` / `status()` / `stage()`: writes pipeline events to LangGraph's custom stream. The event kinds are listed in its docstring. |

## One turn

1. **`abefore_agent`**. Creates a `TurnContext`, kept in memory under
   `instruction_turn_id` until `aafter_agent`. Turns that never get there are
   dropped after `Settings.turn_ttl_seconds`. It then
   selects instructions:
   - Code checks first (`predicate`, `similar`).
   - Then the AI check of each instruction with a `when`: one request for
     all of them (a Decisions model, or a chat model that scores each 1 to 5). Not asked when a required
     code check failed, or while it is kept open for the whole conversation.
   - Resolve: requirements and triggers are applied until stable; `triggers` links
     open, `blocks` links remove; then `overrides` links set instructions aside.
     What applies to this turn is what was just checked or is gated by conditions;
     always-on and merely kept-open instructions are only listed in the prompt.
2. **`awrap_model_call`**, once per reasoning step.
   - Each step picks the tools: a tool connected to instructions ("Only in" a
     section) is offered only while one of them is in play; the others always.
     A `ToolGateMiddleware` placed before this one (`tool_gate.py`) can close tools
     first, by a variable check, an AI decision or similarity. A call to a closed
     tool is refused with an error the model reads. Selected instructions still list
     their tools in the step block ("Tools for this: ...").
   - The system prompt holds the instructions in play. A
     per-step block holds this turn's selected instructions, overridden ones
     and directives.
   - If the model calls tools, the model is told to call them silently: whatever text
     it wrote next to the calls is dropped, and the first called tool with a
     `progress_text` in its metadata has that text shown (`progress_message`), unless
     `Settings.progress_messages` is off.
3. **`awrap_tool_call`**. Emits `tool_call` and `tool_result`. Records
   instructions a tool returns in its artifact (`{"instructions": [...]}`); those
   apply to this turn only.
4. **`abefore_model`**, after tools. Re-checks instructions whose
   `recheck_after_tools` ran (and asks what that unlocked), resolves again, and adds
   tool-returned instructions. Stops tool use
   at `max_steps`.
5. **`aafter_agent`**. Returns the updated `instruction_session`.

The engine does not shorten the history. The host adds LangChain's `SummarizationMiddleware`
(the Agent box does); its summary is the first message, a user message marked
`lc_source: "summarization"` (`is_summary()`), which the engine renders as a summary and
never counts as something the user said.

## State

`InstructionState` adds three keys to the agent's graph state:

- `instruction_session`: what persists across turns. It holds the triggers
  that are kept open (instruction id → the id of the user message they last held on,
  so a summary that removes older messages doesn't shift them) and tags.
- `instruction_turn_id`: links the hooks of one run to its `TurnContext`.
- `vars`: free-form conversation variables. Updates are merged, not replaced.
- `agent_exit`: set when `exit_when` chose an exit (see below).

Two optional middleware arguments:

- `count_sections="<var>"`: each time a section (an instruction with a `then` or tools) is selected,
  `vars[<var>][<its title or id>]` goes up by one, at most once per turn (also after a re-check).
- `exit_when(vars) -> str | None`: called after selection and counting in `abefore_agent`. A returned
  name ends the run there (`jump_to: "end"`, so `aafter_agent` still runs) with no model call; it is
  stored in `agent_exit` and emitted as stage `exit`. Errors in it fail open.

Instructions in `InstructionSelector.instructions` are shared by every
conversation of the agent. Never add per-conversation data there; keep it on
`TurnContext` or in `instruction_session`.

An instruction's `title`, `when` and `then` (and an ai `ToolGate`'s `condition`) may
be templates over `vars`. Pass `text_renderer=(text, vars) -> str` to the middleware
(the studio passes Jinja, `app.templating.render_vars`): around selection and prompt
building, `Instruction.render()` / `one_line()` then show the text filled with this
turn's variables. Outside a turn (caches) they
show the template as written, so those stay the same from turn to turn.

## Failure policy

Selection, re-checks and summaries *fail open*.
They emit a `warning` event and the turn continues with less guidance. Errors
from the reply model and from tools are raised.

## Tests

The offline tests in `backend/tests` drive the middleware through real agent
turns with a scripted chat model and a fake `LLMClient` (see `conftest.py`).
`test_engine_regressions.py` covers the engine-specific fixes.
