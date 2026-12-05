# instruction_engine

A LangChain `AgentMiddleware` (`InstructionMiddleware`) that, on every turn of an
agent, decides which business instructions apply and which tools to offer.

The app uses it in `app/compiler/build.py` (one middleware per Agent node) and
`app/nodes/flow/agent/canvas.py` (turns the canvas into `Instruction`, `Link`,
`GlossaryTerm` and `ContextValue` objects). The package does not import `app`.

## Files

| File | What it holds |
|---|---|
| `definitions.py` | Data types: `Instruction` ("when X, then Y"), `Link` (triggers / requires / blocks / overrides), `GlossaryTerm`, `ContextValue`, `Similarity`, `Evaluation`. |
| `config.py` | `ModelRoutes` (which model each pipeline stage uses), `Settings` (thresholds), `ReasoningLevel`, `Importance`. |
| `middleware.py` | `InstructionMiddleware`: the agent hooks below, prompt assembly, progress messages, history summary. |
| `selection.py` | `InstructionSelector` and `TurnContext`: choosing instructions, resolving links, choosing tools, pruning the active set. |
| `prefilter.py` | Embedding-based recall: `SemanticPrefilter` (one logistic regression per instruction), tool scoring, `GlossarySelector`. |
| `stages.py` | Single LLM stages: enrichment (with a JSON cache), summary, fallback progress message. |
| `prompts.py` | Every prompt text and conversation rendering. |
| `llm_client.py` | `LLMClient`: structured JSON calls, embeddings and the batch "decide" call on an OpenAI-compatible endpoint (OpenRouter by default). Uses one shared HTTP pool per event loop. |
| `events.py` | `emit()` / `status()` / `stage()`: writes pipeline events to LangGraph's custom stream. The event kinds are listed in its docstring. |

## One turn

1. **Startup, once** (`ainit`). Enrichment writes trigger and non-trigger example
   messages for instructions that have none, and flags instructions that refer to
   others. Results are cached on disk by a hash of the instruction text. Then the
   semantic prefilter is trained on those examples.
2. **`abefore_agent`**. Creates a `TurnContext`, kept in memory under
   `instruction_turn_id` until `aafter_agent`. Turns that never get there are
   dropped after `Settings.turn_ttl_seconds`. It loads the context values, then
   selects instructions and glossary terms in parallel:
   - *Exact* instructions (with a `predicate` or `similar`) decide by their own rule.
   - The others get a strategy from the reasoning level and their importance:
     `ALWAYS` (5 instructions or fewer), `SEMANTIC` (the prefilter only admits
     them to the session's *active set*), or `LLM_CHECK` (a per-turn verdict from
     the batch model, or from one relevance call per instruction).
   - `LOW` importance and bare cross-referential instructions skip selection and
     are always in the prompt.
   - Links are applied until stable: triggers add, requires drop, blocks remove.
     Then overrides and `priority` set instructions aside.
3. **`awrap_model_call`**, once per reasoning step.
   - Each step picks the tools: a tool connected to instructions ("Only in" a
     section) is offered only while one of them is in play; the others always.
     A `ToolGateMiddleware` placed before this one (`tool_gate.py`) can close tools
     first, by a variable check, an AI decision or similarity. A call to a closed
     tool is refused with an error the model reads. Selected instructions still list
     their tools in the step block ("Tools for this: ...").
   - The system prompt holds the instructions in play and the glossary. A
     per-step block holds this turn's selected instructions, overridden ones
     and directives.
   - If the model calls tools: a progress sentence is kept, trimmed or written,
     depending on `progress_mode`.
4. **`awrap_tool_call`**. Emits `tool_call` and `tool_result`. Records
   instructions a tool returns in its artifact (`{"instructions": [...]}`); those
   apply to this turn only.
5. **`abefore_model`**, after tools. Re-checks instructions whose
   `recheck_after_tools` ran, and adds tool-returned instructions. Stops tool use
   at `max_steps`.
6. **`aafter_agent`**. Summarizes old history once it passes the token threshold
   for the reasoning level, prunes the active set, and returns the updated
   `instruction_session`.

## State

`InstructionState` adds three keys to the agent's graph state:

- `instruction_session`: what persists across turns. It holds the active set
  (instruction id → user-message index), evicted ids, glossary terms, the history
  summary and tags.
- `instruction_turn_id`: links the hooks of one run to its `TurnContext`.
- `vars`: free-form conversation variables. Updates are merged, not replaced.

Instructions in `InstructionSelector.instructions` are shared by every
conversation of the agent. Never add per-conversation data there; keep it on
`TurnContext` or in `instruction_session`.

An instruction's `title`, `when` and `then` (and an ai `ToolGate`'s `condition`) may
be templates over `vars`. Pass `text_renderer=(text, vars) -> str` to the middleware
(the studio passes Jinja, `app.templating.render_vars`): around selection and prompt
building, `Instruction.render()` / `one_line()` then show the text filled with this
turn's variables. Outside a turn (enrichment, prefilter training, cache keys) they
show the template as written, so those stay the same from turn to turn.

## Failure policy

Selection, re-checks, tool scoring, summaries and progress messages *fail open*.
They emit a `warning` event and the turn continues with less guidance. Errors
from the reply model and from tools are raised.

## Tests

The offline tests in `backend/tests` drive the middleware through real agent
turns with a scripted chat model and a fake `LLMClient` (see `conftest.py`).
`test_engine_regressions.py` covers the engine-specific fixes.
