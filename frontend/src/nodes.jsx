import { useEffect } from 'react'
import { BaseEdge, EdgeLabelRenderer, Handle, Position, getBezierPath, getSmoothStepPath, useReactFlow, useUpdateNodeInternals } from '@xyflow/react'
import { describeRows, uid } from './logic.js'

// ════════════════════════════════════════════════════════════════════════════
// Box catalogue. Two canvases:
//   flow   — the project's LangGraph flow (state, agent, llm, router, set_state, replies, human_input, response)
//   agent  — inside one Agent box: what guides it (instruction, condition, tool, knowledge, …)
// Field names match backend/app/schema.py.
// ════════════════════════════════════════════════════════════════════════════

export const FLOW_DEFS = {
  state: {
    label: 'State', icon: '▶', color: '#12805c', dots: { in: false, out: true },
    hint: 'The flow’s variables',
    help: 'Every message runs the flow from here. Declare the variables the flow keeps per conversation.',
    data: () => ({ title: 'State', variables: [] }),
  },
  agent: {
    label: 'Agent', icon: '🤖', color: '#dc0005',
    hint: 'Talks, uses tools, follows instructions',
    help: 'A tool-using agent. Double-click (or “Open canvas”) to draw its instructions, conditions and tools.',
    data: () => ({
      title: 'Agent', name: 'Assistant', description: 'You help users politely and briefly.', model: null, engine_models: {},
      reasoning_level: 'medium', max_steps: 10, progress_messages: 'encourage',
      check_replies: false, check_tool_calls: false, canvas: { nodes: [], edges: [] },
    }),
  },
  llm: {
    label: 'LLM call', icon: '✨', color: '#0072c6',
    hint: 'One prompt → text or JSON fields',
    help: 'Runs one prompt. Text goes to a variable; JSON fields are written to variables of the same name. It never answers the user.',
    data: () => ({ title: 'LLM call', model: null, system: '', prompt: '', include_history: false, output: 'text', fields: [], write_to: '' }),
  },
  router: {
    label: 'Router', icon: '🔀', color: '#d97706', dots: { in: true, out: false },
    hint: 'Picks the next box',
    help: 'Each route has its own connection dot. Check variables: the first route whose condition is true wins. AI decides: a model picks the route that fits. Similarity: the route with the closest example message wins. Nothing fits → “else”.',
    data: () => ({ title: 'Router', mode: 'rules', routes: [{ id: 'route_1', label: 'Route 1', expression: '', description: '', conditions: [], match: 'all' }], model: null }),
  },
  set_state: {
    label: 'Set variables', icon: '🧮', color: '#7c3aed',
    hint: 'Change variables, no AI',
    help: 'Sets, adds to or computes variables (Jinja formulas over state and the last message), then goes on.',
    data: () => ({ title: 'Set variables', updates: [{ variable: '', action: 'set', input: '' }] }),
  },
  human_input: {
    label: 'Ask the user', icon: '✋', color: '#be185d',
    hint: 'Waits for the next message',
    help: 'Sends the question (optional) and pauses the flow. The next user message is the answer: it is saved to a variable and the flow continues from here instead of from State.',
    data: () => ({ title: 'Ask the user', prompt: '', write_to: '', skip_if_filled: true }),
  },
  replies: {
    label: 'Replies', icon: '🗂️', color: '#0e7490',
    hint: 'Several fixed replies in one box',
    help: 'One fixed text per row, each with its own dot. Connect a router route to the row it should answer with. The turn ends after it.',
    data: () => ({ title: 'Replies', replies: [{ id: uid('reply'), label: 'Reply 1', text: '' }] }),
  },
  response: {
    label: 'Response', icon: '■', color: '#59585f', dots: { in: true, out: false },
    hint: 'Where turns end',
    help: 'The turn ends here. Agents and Replies can only connect to this block. A box with no outgoing connection also ends the turn.',
    data: () => ({ title: 'Response' }),
  },
}

export const AGENT_DEFS = {
  instruction: {
    label: 'Instruction', icon: '📋', color: '#0ea5e9',
    hint: 'When this happens, do that',
    help: '“When” describes the situation (empty = always). “Then” says what to do. Connect tools it may use, a Condition to limit it, or other instructions to order them.',
    data: () => ({ title: 'New instruction', when: '', then: '', importance: 'normal', priority: 0, check_reply: false, check_tool_calls: false, trigger_examples: [], non_trigger_examples: [] }),
  },
  condition: {
    label: 'Condition', icon: '⚡', color: '#f59e0b',
    hint: 'Turns instructions on only while something is true',
    help: 'Check variables exactly (in code, no AI cost; re-checked after tools change them), describe a situation and let the AI decide, or compare the message with examples (similarity).',
    data: () => ({ title: 'New condition', mode: 'expression', conditions: [], match: 'all', expression: '', condition: '' }),
  },
  tool: {
    label: 'Tool', icon: '🛠️', color: '#10b981', dots: { in: true, out: false },
    hint: 'An action it can run: API, MCP, Python or mock',
    help: 'Inputs the model fills, and responses checked top to bottom. A response can update variables. Not connected → always available.',
    data: () => ({ title: '', name: 'new_tool', description: '', kind: 'mock', consequential: false, parameters: [],
      cases: [{ label: 'Default', conditions: [], match: 'all', when: '', set_state: [], output: '{"ok": true}' }],
      http: { method: 'POST', url: '', headers: [], query: [], body: '{{ args | tojson }}', timeout: 30 },
      code: 'def run(args, state):\n    # args: the inputs the model filled in; state: the variables\n    return {"ok": True}\n', timeout: 20,
      server: { transport: 'http', url: '', headers: [], command: '', args: [], env: [] }, mcp_tool: '',
      output: '', set_state: [] }),
  },
  knowledge: {
    label: 'Knowledge', icon: '📚', color: '#0d9488', dots: { in: true, out: false },
    hint: 'Searches a knowledge base',
    help: 'As a tool, the agent searches when it needs to (connect it to instructions to offer it only with them). Every turn: the best answers for the message are added to the agent’s context automatically.',
    data: () => ({ title: '', kb_id: '', name: 'search_knowledge', description: '', mode: 'tool', query: '', top_k: 3, threshold: 0.3, filters: [] }),
  },
  glossary: {
    label: 'Glossary', icon: '🏷️', color: '#64748b', dots: { in: false, out: false },
    hint: 'Words the agent must understand',
    help: 'Company terms, product names and abbreviations. The relevant ones are added to the prompt each turn.',
    data: () => ({ title: 'Glossary', terms: [{ name: '', description: '', synonyms: '' }] }),
  },
  context_value: {
    label: 'Context value', icon: '📌', color: '#8b5cf6', dots: { in: false, out: false },
    hint: 'A fact the agent always sees',
    help: 'Rendered each turn (Jinja over variables) and shown to the agent as context, e.g. the customer tier or today’s date.',
    data: () => ({ title: '', name: '', value: '', description: '' }),
  },
}

export const ALL_DEFS = { ...FLOW_DEFS, ...AGENT_DEFS }

const clip = (s, n = 110) => ((s || '').length > n ? s.slice(0, n).trimEnd() + '…' : (s || ''))

// {{ state.x }} shown as a chip instead of raw Jinja.
export function Pretty({ text, n = 110 }) {
  const parts = clip(text, n).split(/(\{\{[^}]*\}\}|`[^`]+`)/g)
  return <>{parts.map((p, i) => {
    if (p.startsWith('{{')) return <span key={i} className="pill">{p.slice(2, -2).trim().replace(/^state\./, '')}</span>
    if (p.startsWith('`')) return <code key={i}>{p.slice(1, -1)}</code>
    return p
  })}</>
}

const Line = ({ k, children }) => <div className="kv"><span>{k}</span><div>{children}</div></div>

function Shell({ id, type, data, selected, children, extraHandles, noTarget, boxWidth }) {
  const def = ALL_DEFS[type]
  const dots = def.dots || { in: true, out: true }
  const { deleteElements } = useReactFlow()
  const turn = data._turn
  const issues = data._issues || []
  const err = issues.find((i) => i.level === 'error')
  return (
    <div className={`fnode ${selected ? 'sel' : ''} ${err ? 'err' : ''} ${turn ? 'turn-on' : ''}`} style={{ '--c': def.color, width: boxWidth }}>
      {!noTarget && <Handle type="target" position={Position.Top} isConnectable={dots.in} className={dots.in ? '' : 'dot-off'} />}
      {type !== 'state' && <button className="node-x" title="Delete" onClick={(e) => { e.stopPropagation(); deleteElements({ nodes: [{ id }] }) }}>×</button>}
      <div className="fnode-head"><span className="fnode-icon">{def.icon}</span><span className="fnode-kind">{def.label}</span>
        {turn && <span className="turn-badge" title={turn.why || 'Took part in the last test-chat turn'}>{turn.label || '✓ This turn'}</span>}</div>
      {data.title && <div className="fnode-title">{data.title}</div>}
      <div className="fnode-body">{children}</div>
      {data._scope && <div className={`fnode-scope ${data._scope.warn ? 'warn' : ''}`}>{data._scope.text}</div>}
      {issues.length > 0 && <div className={`fnode-err ${err ? '' : 'soft'}`}>{issues.slice(0, 3).map((i, k) => <div key={k}>⚠ {i.message}</div>)}</div>}
      {extraHandles || <Handle type="source" position={Position.Bottom} isConnectable={dots.out} className={dots.out ? '' : 'dot-off'} />}
    </div>
  )
}

// ── flow boxes ───────────────────────────────────────────────────────────────

function StateNode(p) {
  const vars = p.data.variables || []
  return <Shell {...p} type="state">
    {vars.length > 0
      ? <Line k="Variables">{vars.filter((v) => v.name).map((v) => <span key={v.name} className="pill" title={`${v.type}${v.default !== undefined && v.default !== '' ? ` = ${v.default}` : ''}`}>{v.name}</span>)}</Line>
      : <div className="muted">No variables yet</div>}
  </Shell>
}

function AgentNode(p) {
  const canvas = p.data.canvas || { nodes: [] }
  const count = (t) => canvas.nodes.filter((n) => n.type === t).length
  const parts = [['instruction', 'instructions'], ['condition', 'conditions'], ['tool', 'tools'], ['knowledge', 'knowledge']]
    .map(([t, l]) => [count(t), l]).filter(([c]) => c > 0)
  return <Shell {...p} type="agent">
    <Line k="Name"><b>{p.data.name || 'Assistant'}</b></Line>
    <Line k="Model">{p.data._model ? <code>{p.data._model}</code> : <span className="warn">pick one</span>}</Line>
    {p.data.description && <div className="desc"><Pretty text={p.data.description} n={90} /></div>}
    {p.data._interactive === false
      ? p.data.write_to && <Line k="Saves to"><span className="pill">{p.data.write_to}</span></Line>
      : p.data.stream === false && <span className="tag">no streaming</span>}
    <div className="agent-counts">{parts.length ? parts.map(([c, l]) => <span key={l} className="tag">{c} {l}</span>) : <span className="muted">Empty canvas</span>}</div>
    <button className="open-canvas nodrag" onClick={(e) => { e.stopPropagation(); p.data._open?.(p.id) }}>Open canvas ↘</button>
  </Shell>
}

function LLMNode(p) {
  const d = p.data
  const where = d.output === 'json'
    ? <Line k="Writes">{(d.fields || []).map((f) => <span key={f.name} className="pill">{f.name}</span>)}</Line>
    : <Line k="Result">{d.write_to ? <span className="pill">{d.write_to}</span> : <span className="muted">—</span>}</Line>
  return <Shell {...p} type="llm">
    <div className="desc"><Pretty text={d.prompt} n={90} /></div>
    {where}
  </Shell>
}

// Boxes with one dot per route or reply grow sideways so each column stays readable.
const columns = (count) => Math.max(260, count * 118 + 24)

function RouterNode(p) {
  const d = p.data
  const routes = [...(d.routes || []), { id: 'else', label: 'else' }]
  return <Shell {...p} type="router" extraHandles={<></>} boxWidth={columns(routes.length)}>
    <Line k="Decides">{d.mode === 'llm' ? 'AI decides' : d.mode === 'similarity' ? 'Similarity' : 'Check variables'}</Line>
    <div className="routes">
      {routes.map((r) => <div key={r.id} className={`route ${r.id === 'else' ? 'else' : ''} ${d._turn?.route === r.id ? 'chosen' : ''}`}>
        <span className="route-l">{r.label || r.id}</span>
        {r.id !== 'else' && <span className="route-d">{d.mode === 'llm' ? clip(r.description, 46) : d.mode === 'similarity' ? clip((r.examples || []).filter(Boolean).join(' · '), 46) || '—' : (describeRows(r.conditions, r.match) || clip(r.expression, 46) || '—')}</span>}
        <Handle type="source" position={Position.Bottom} id={r.id} className="route-dot" />
      </div>)}
    </div>
  </Shell>
}

function SetStateNode(p) {
  const ups = (p.data.updates || []).filter((u) => u.variable)
  return <Shell {...p} type="set_state">
    {ups.length ? ups.slice(0, 5).map((u, i) => <Line key={i} k={u.variable}>{u.action === 'add' ? `+ ${u.input}` : u.action === 'formula' ? <code>{clip(String(u.input ?? ''), 40)}</code> : `= ${u.input ?? ''}`}</Line>)
      : <div className="warn">Nothing to set yet</div>}
  </Shell>
}

function HumanInputNode(p) {
  const d = p.data
  return <Shell {...p} type="human_input">
    {d.prompt ? <Line k="Asks"><span className="quote">“<Pretty text={d.prompt} n={90} />”</span></Line> : <div className="muted">Waits without asking</div>}
    <Line k="Saves to">{d.write_to ? <span className="pill">{d.write_to}</span> : <span className="muted">— (only in the history)</span>}</Line>
    {d.write_to && d.skip_if_filled !== false && <div className="tiny">Skipped once {d.write_to} has a value</div>}
  </Shell>
}

function RepliesNode(p) {
  const rows = p.data.replies || []
  const update = useUpdateNodeInternals()
  const key = rows.map((r) => r.id).join()
  useEffect(() => { update(p.id) }, [key, p.id, update])
  return <Shell {...p} type="replies" noTarget boxWidth={columns(rows.length)}>
    <div className="replies">
      {rows.map((r, i) => <div key={r.id} className="reply">
        {/* on the box's top edge, above its column, so the line doesn't run across the title */}
        <Handle type="target" position={Position.Top} id={r.id} className="reply-dot" style={{ left: `${((i + 0.5) / rows.length) * 100}%` }} />
        <span className="route-l">{r.label || `Reply ${i + 1}`}</span>
        {r.text ? <span className="quote">“<Pretty text={r.text} n={70} />”</span> : <span className="warn">No text yet</span>}
      </div>)}
      {!rows.length && <div className="warn">No replies yet</div>}
    </div>
  </Shell>
}

// A long bar under everything that answers. `_slots` puts one anchor above each source, so the
// connections drop straight down instead of crowding into one point.
function ResponseNode({ id, data, selected }) {
  const slots = data._slots || []
  const update = useUpdateNodeInternals()
  const key = `${data._width}:${slots.map((s) => `${s.id}@${Math.round(s.left)}`).join()}`
  useEffect(() => { update(id) }, [key, id, update])
  const err = (data._issues || []).find((i) => i.level === 'error')
  return <div className={`respbar ${selected ? 'sel' : ''} ${err ? 'err' : ''} ${data._turn ? 'turn-on' : ''}`} style={{ width: data._width || 250 }}>
    <Handle type="target" position={Position.Top} className="resp-drop" />
    {slots.map((s) => <Handle key={s.id} type="target" position={Position.Top} id={`in:${s.id}`} isConnectable={false} className="resp-slot" style={{ left: s.left }} />)}
    <span>■ {data.title || 'Response'}</span><small>the turn ends here</small>
    {err && <small className="resp-err">⚠ {err.message}</small>}
  </div>
}

// ── agent canvas boxes ───────────────────────────────────────────────────────

function InstructionNode(p) {
  const d = p.data
  return <Shell {...p} type="instruction">
    {d.when ? <Line k="When"><Pretty text={d.when} n={90} /></Line> : null}
    {d.then ? <Line k="Then"><Pretty text={d.then} n={130} /></Line> : <div className="warn">Nothing to do yet</div>}
    {(d.importance === 'high' || d.importance === 'low' || d.check_reply || d.check_tool_calls) && <div className="chips">
      {d.importance === 'high' && <span className="tag hi">high importance</span>}
      {d.importance === 'low' && <span className="tag">always in prompt</span>}
      {d.check_reply && <span className="tag">checks reply</span>}
      {d.check_tool_calls && <span className="tag">checks tool calls</span>}
    </div>}
  </Shell>
}

function ConditionNode(p) {
  const d = p.data
  return <Shell {...p} type="condition">
    {d.mode === 'ai'
      ? <Line k="AI decides">“{clip(d.condition, 90)}”</Line>
      : d.mode === 'similarity'
      ? <Line k="Similarity">“{clip((d.examples || []).filter(Boolean).join(' · '), 90) || '—'}”</Line>
      : <Line k="True when">{d.conditions?.length ? <b>{describeRows(d.conditions, d.match)}</b> : <code>{clip(d.expression, 60) || '—'}</code>}</Line>}
    {d._setBy?.length > 0 && <Line k="Changed by">{d._setBy.map((t) => <span key={t} className="pill">{t}</span>)}</Line>}
  </Shell>
}

export const TOOL_KINDS = { mock: 'Mock responses', http: 'HTTP request', python: 'Python code', mcp: 'MCP server' }

function ToolNode(p) {
  const d = p.data
  const kind = d.kind || 'mock'
  const params = d.parameters || []
  const cases = d.cases || []
  const updates = [...new Set([...(kind === 'mock' ? cases.flatMap((c) => c.set_state || []) : d.set_state || [])].map((s) => s.variable).filter(Boolean))]
  return <Shell {...p} type="tool" data={{ ...d, title: d.title || d.name }}>
    <Line k="Kind"><span className="tag">{TOOL_KINDS[kind]}</span></Line>
    {d.title && <Line k="Name"><code>{d.name}</code></Line>}
    {d.description && <div className="desc">{clip(d.description, 80)}</div>}
    {params.length > 0 && <Line k="Inputs">{params.map((x) => x.name).join(', ')}</Line>}
    {kind === 'mock' && <Line k="Responses"><ol className="cases">{cases.slice(0, 4).map((c, i) => <li key={i}>{c.label || `Response ${i + 1}`}</li>)}
      {cases.length > 4 && <li className="more">+{cases.length - 4} more</li>}</ol></Line>}
    {kind === 'http' && <Line k={d.http?.method || 'POST'}><code>{clip(d.http?.url, 48) || '—'}</code></Line>}
    {kind === 'mcp' && <Line k="Calls"><code>{d.mcp_tool || d.name}</code> <span className="muted">on {clip(d.server?.transport === 'stdio' ? d.server?.command : d.server?.url, 36) || '—'}</span></Line>}
    {updates.length > 0 && <Line k="Updates">{updates.map((v) => <span key={v} className="pill">{v}</span>)}</Line>}
    {d.consequential && <span className="tag hi">asks before running</span>}
  </Shell>
}

function KnowledgeNode(p) {
  const d = p.data
  const kb = d._kb
  return <Shell {...p} type="knowledge" data={{ ...d, title: d.title || kb?.name }}>
    <Line k="Base">{kb ? <>{kb.name} <span className="muted">· {kb.count} records</span></> : <span className="warn">{d.kb_id ? 'not found' : 'pick one'}</span>}</Line>
    <Line k="How">{d.mode === 'auto' ? 'searched every turn' : <>tool <code>{d.name}</code></>}</Line>
    {(d.filters || []).filter((f) => f.field).length > 0 && <Line k="Filters">{d.filters.filter((f) => f.field).map((f) => f.field).join(', ')}</Line>}
  </Shell>
}

function GlossaryNode(p) {
  const terms = p.data.terms || []
  return <Shell {...p} type="glossary">
    {terms.filter((t) => t.name).length === 0 && <div className="warn">No terms yet</div>}
    {terms.filter((t) => t.name).slice(0, 6).map((t, i) => <Line key={i} k={t.name}>{clip(t.description, 70)}</Line>)}
    {terms.length > 6 && <div className="tiny">+{terms.length - 6} more</div>}
  </Shell>
}

function ContextValueNode(p) {
  const d = p.data
  return <Shell {...p} type="context_value">
    <Line k={d.name || '…'}><Pretty text={d.value} n={80} /></Line>
    {d.description && <div className="tiny">{clip(d.description, 80)}</div>}
  </Shell>
}

export const nodeTypes = {
  state: StateNode, agent: AgentNode, llm: LLMNode, router: RouterNode, response: ResponseNode, replies: RepliesNode,
  set_state: SetStateNode, human_input: HumanInputNode,
  instruction: InstructionNode, condition: ConditionNode, tool: ToolNode, knowledge: KnowledgeNode,
  glossary: GlossaryNode, context_value: ContextValueNode,
}

// ── edges ────────────────────────────────────────────────────────────────────

export const EDGE_KINDS = {
  next: { label: '', color: '#808086', help: 'Runs next' },
  route: { label: '', color: '#d97706', help: 'Runs when the router picks this route' },
  uses: { label: 'uses', color: '#10b981', help: 'The instruction may call this tool or search this knowledge' },
  only_when: { label: 'only when', color: '#f59e0b', help: 'The instruction applies only while the condition holds' },
  and: { label: 'and', color: '#f59e0b', help: 'The lower condition counts only while the upper one holds too' },
  requires: { label: 'after', color: '#0ea5e9', help: 'The lower instruction applies only while the upper one does' },
  triggers: { label: 'triggers', color: '#6366f1', help: 'When the upper applies, the lower applies too' },
  blocks: { label: 'blocks', color: '#e11d48', help: 'When the upper applies, the lower is switched off' },
  overrides: { label: 'overrides', color: '#9333ea', help: 'When both apply, only the upper is followed' },
}
export const LINK_KINDS = ['requires', 'triggers', 'blocks', 'overrides']

const RULES = ['instruction', 'condition']
const TOOLS = ['tool', 'knowledge']

// What a connection between two agent-canvas boxes means (mirrors compiler/agent_canvas.py).
export function agentEdgeMeaning(a, b) {
  if (RULES.includes(a) && RULES.includes(b)) {
    if (a === 'condition' && b === 'condition') return 'and'
    if (a === 'condition' || b === 'condition') return 'only_when'
    return 'link'
  }
  if ((RULES.includes(a) && TOOLS.includes(b)) || (RULES.includes(b) && TOOLS.includes(a))) return 'uses'
  return null
}

// Boxes that talk to a user: not offered in non-interactive projects.
export const SPEAKING = ['replies', 'human_input']

export function flowEdgeAllowed(a, b, interactive = true) {
  if (!a || !b || b === 'state' || a === 'response' || !FLOW_DEFS[a] || !FLOW_DEFS[b]) return false
  // An agent or a reply ends the turn.
  return !interactive || !['agent', 'replies'].includes(a) || b === 'response'
}

function LabeledEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, markerEnd, data, selected }) {
  const smooth = data?.smooth
  // In the flow, lines turn just below the box they leave and then drop down the target's column.
  const centerY = smooth && targetY > sourceY + 40 ? Math.min(sourceY + 24 + (data?.lane || 0) * 16, targetY - 20) : undefined
  const [path, x, y] = (smooth ? getSmoothStepPath : getBezierPath)({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 14, centerY })
  const { deleteElements } = useReactFlow()
  const kind = EDGE_KINDS[data?.kind] || EDGE_KINDS.next
  const label = data?.label ?? kind.label
  const turn = data?.turn
  return <>
    <BaseEdge id={id} path={path} markerEnd={markerEnd} interactionWidth={22} className={turn ? `turn-${turn}` : ''}
      style={{ stroke: kind.color, strokeWidth: selected || turn === 'new' ? 3 : 2 }} />
    <EdgeLabelRenderer>
      <div className={`edge-label nodrag nopan ${selected ? 'active' : ''} ${label ? '' : 'bare'} ${turn ? `turn-${turn}` : ''}`} title={kind.help}
        style={{ transform: `translate(-50%, -50%) translate(${x}px, ${y}px)`, '--c': kind.color }}>
        {data?.onKind
          ? <select className="edge-kind" value={data.kind} onChange={(e) => data.onKind(id, e.target.value)}>
            {LINK_KINDS.map((k) => <option key={k} value={k}>{EDGE_KINDS[k].label}</option>)}
          </select>
          : label}
        <button title="Remove connection" onClick={() => deleteElements({ edges: [{ id }] })}>×</button>
      </div>
    </EdgeLabelRenderer>
  </>
}

export const edgeTypes = { labeled: LabeledEdge }

// ── “where does this apply” line at the bottom of agent-canvas boxes ─────────

const writes = (n) => new Set([...(n.data.cases || []).flatMap((c) => c.set_state || []), ...(n.data.set_state || [])].map((u) => u.variable).filter(Boolean))
const reads = (n) => new Set([...(n.data.expression || '').matchAll(/state\.(\w+)/g)].map((m) => m[1]))

export function setters(node, nodes) {
  if (node.type !== 'condition' || (node.data.mode || 'expression') !== 'expression') return []
  const r = reads(node)
  return nodes.filter((t) => t.type === 'tool' && [...writes(t)].some((v) => r.has(v))).map((t) => t.data.name)
}

export function scopeOf(node, nodes, edges) {
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const name = (n) => n.data.title || n.data.name || ALL_DEFS[n.type].label
  const list = (ns) => ns.map(name).join(', ')
  const linked = edges.filter((e) => e.source === node.id || e.target === node.id)
    .map((e) => byId[e.source === node.id ? e.target : e.source]).filter(Boolean)
  switch (node.type) {
    case 'instruction': {
      const conds = linked.filter((n) => n.type === 'condition')
      const after = edges.filter((e) => e.target === node.id && byId[e.source]?.type === 'instruction' && (e.data?.kind || 'requires') === 'requires').map((e) => byId[e.source])
      if (conds.length) return { text: `⚡ Only while: ${list(conds)}` }
      if (after.length) return { text: `⏭ After: ${list(after)}` }
      if (!node.data.when?.trim()) return { text: '🌐 Always applies' }
      return { text: '🧠 Applies when the situation matches' }
    }
    case 'condition': {
      const on = linked.filter((n) => n.type === 'instruction')
      return on.length ? { text: `Switches: ${list(on)}` } : { text: '⚠ Not connected to anything', warn: true }
    }
    case 'tool': {
      const by = linked.filter((n) => RULES.includes(n.type))
      return by.length ? { text: `Offered with: ${list(by)}` } : { text: '🌐 Always available' }
    }
    case 'knowledge': {
      if (node.data.mode === 'auto') return { text: '🌐 Searched for every message' }
      const by = linked.filter((n) => RULES.includes(n.type))
      return by.length ? { text: `Offered with: ${list(by)}` } : { text: '🌐 Always available' }
    }
    case 'glossary': return { text: '🌐 Relevant terms are added each turn' }
    case 'context_value': return { text: '🌐 Shown to the agent every turn' }
    default: return null
  }
}
