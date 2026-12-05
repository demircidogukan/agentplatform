import { Check, Field, JText, ModelSelect, SYS } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'agent', order: 1, endsTurn: true,
  label: 'Agent', icon: '🤖', color: '#dc0005',
  hint: 'Talks, uses tools, follows instructions',
  help: 'A tool-using agent. Double-click (or “Open canvas”) to draw its instructions, conditions and tools.',
  data: () => ({
    title: 'Agent', name: 'Assistant', description: 'You help users politely and briefly.', prompt: '{{ state.user_message }}', model: null, engine_models: {},
    reasoning_level: 'medium', max_steps: 10, progress_messages: 'encourage',
    canvas: { nodes: [], edges: [] },
  }),
}

function Box(p) {
  const canvas = p.data.canvas || { nodes: [] }
  const count = (t) => canvas.nodes.filter((n) => n.type === t).length
  const parts = [['instruction', 'instructions'], ['condition', 'conditions'], ['tool', 'tools']]
    .map(([t, l]) => [count(t), l]).filter(([c]) => c > 0)
  return <Shell {...p} def={def}>
    <Line k="Name"><b>{p.data.name || 'Assistant'}</b></Line>
    <Line k="Model">{p.data._model ? <code>{p.data._model}</code> : <span className="warn">pick one</span>}</Line>
    {p.data.description && <div className="desc"><Pretty text={p.data.description} n={90} /></div>}
    {p.data.prompt && <Line k="User prompt"><Pretty text={p.data.prompt} n={60} /></Line>}
    {p.data._interactive !== false && p.data.stream === false && <span className="tag">no streaming</span>}
    <div className="agent-counts">{parts.length ? parts.map(([c, l]) => <span key={l} className="tag">{c} {l}</span>) : <span className="muted">Empty canvas</span>}</div>
    <button className="open-canvas nodrag" onClick={(e) => { e.stopPropagation(); p.data._open?.(p.id) }}>Open canvas ↘</button>
  </Shell>
}

// How each engine role is shown, in display order. Which roles exist and which models fit them
// come from the server (GET /api/models: roles, role_rules); a role missing here is shown by its id.
const ROLE_TEXT = {
  relevance: ['Decision: which instructions apply', 'Picks the instructions that fit each message'],
  progress: ['Progress messages', 'Writes the short “one moment…” message before slow tools'],
  summarizer: ['History summary', 'Summarises long conversations'],
  enrichment: ['Example writer', 'Writes example messages for instructions (once, cached)'],
  embedding: ['Embedding: instruction and glossary search', 'Pre-filters instructions and glossary terms'],
}

// [role, title, hint, rules] for the roles the server lists.
function engineRoles(catalog) {
  const roles = catalog?.roles || []
  const order = [...Object.keys(ROLE_TEXT).filter((r) => roles.includes(r)), ...roles.filter((r) => !ROLE_TEXT[r])]
  return order.map((r) => [r, ...(ROLE_TEXT[r] || [r, '']), catalog.role_rules?.[r] || { kinds: ['chat'], decisions_api: false }])
}

// The system prompt (role, instructions) is written on the agent's canvas; this holds what goes in and the settings.
function Editor({ d, set, ctx, id }) {
  const engine = d.engine_models || {}
  const setEngine = (patch) => set({ engine_models: { ...engine, ...patch } })
  const roles = engineRoles(ctx.catalog)
  const missing = roles.filter(([k]) => !engine[k]).length
  return <>
    <Field label="Agent name" hint="How the agent refers to itself."><input value={d.name || ''} onChange={(e) => set({ name: e.target.value })} /></Field>
    <Field label="User prompt" hint="The model reads this as the user’s message; the chat history keeps what the user really wrote.">
      <JText rows={3} value={d.prompt || ''} onChange={(prompt) => set({ prompt })} variables={ctx.readable} extra={SYS} />
    </Field>
    <Field label="Conversation model" hint="Talks with the user: writes the replies and decides tool calls.">
      <ModelSelect value={d.model} onChange={(model) => set({ model })} models={ctx.models} />
    </Field>
    <details className="more-box" open={missing > 0 || undefined}>
      <summary>Other models <small className={missing ? 'warn' : ''}>{missing ? `${missing} to pick` : 'all picked'}</small></summary>
      <div className="tiny" style={{ marginBottom: 8 }}>The instruction engine makes its own, smaller model calls. Pick one for each; a model has to be added in ⚙ Models before it can be picked.</div>
      {roles.map(([k, label, help, rules]) => <Field key={k} label={label} hint={help}>
        <ModelSelect value={engine[k]} models={ctx.models} kind={rules.kinds[0]} llms={rules.kinds.includes('chat')} decisionsApi={rules.decisions_api}
          onChange={(v) => setEngine(k === 'relevance' ? { [k]: v, batch_relevance: null } : { [k]: v })} />
      </Field>)}
    </details>
    <div className="row">
      <Field label="Reasoning">
        <select value={d.reasoning_level || 'medium'} onChange={(e) => set({ reasoning_level: e.target.value })}>
          {['min', 'low', 'medium', 'high', 'max'].map((x) => <option key={x}>{x}</option>)}
        </select>
      </Field>
    </div>
    {ctx.interactive && <div style={{ marginBottom: 12 }}><Check checked={d.stream !== false} onChange={(stream) => set({ stream })}>Stream</Check></div>}
    <div className="row">
      <Field label="Max tool steps per turn"><input type="number" min={1} max={50} value={d.max_steps ?? 10} onChange={(e) => set({ max_steps: Number(e.target.value) || 1 })} /></Field>
      {ctx.interactive && <Field label="Progress messages">
        <select value={d.progress_messages || 'encourage'} onChange={(e) => set({ progress_messages: e.target.value })}>
          <option value="encourage">Before slow tools</option>
          <option value="passthrough">Only if the model writes one</option>
          <option value="discourage">Never</option>
        </select>
      </Field>}
    </div>
    <button className="primary wide" onClick={() => ctx.openCanvas(id)}>Open the agent canvas ↘</button>
  </>
}

export default { ...def, Box, Editor }
