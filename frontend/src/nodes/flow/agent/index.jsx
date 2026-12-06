import { Check, Field, JText, ModelSelect, SYS } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'agent', order: 1, endsTurn: true,
  label: 'Agent', icon: '🤖', color: '#dc0005',
  hint: 'Talks, uses tools, follows instructions',
  help: 'A tool-using agent. Double-click (or “Open canvas”) to draw its instructions, conditions and tools.',
  data: () => ({
    title: 'Agent', name: 'Assistant', description: 'You help users politely and briefly.', prompt: '{{ state.user_message }}', model: null, engine_models: {},
    max_steps: 10, progress_messages: 'encourage', history: 'shared',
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
    {p.data.history === 'own' && <span className="tag">own history</span>}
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
  embedding: ['Embedding: similarity', 'Used by Similarity checks'],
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
    <Field label="Conversation history" hint={d.history === 'own'
      ? 'Sees only the turns this agent answered: no fixed replies, questions or other agents. Its history and summary are its own.'
      : 'Sees the whole conversation as the user does: fixed replies, questions and other agents included.'}>
      <select value={d.history || 'shared'} onChange={(e) => set({ history: e.target.value })}>
        <option value="shared">Shared: the whole conversation</option>
        <option value="own">Own: only the turns it answered</option>
      </select>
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
