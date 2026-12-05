import { describeRows } from '../../../logic.js'
import { Line, Shell, clip } from '../../shared.jsx'
import Editor from './Editor.jsx'
import { TOOL_KINDS } from './kinds.js'

const def = {
  type: 'tool', order: 2,
  label: 'Tool', icon: '🛠️', color: '#10b981', dots: { in: true, out: false },
  hint: 'An action it can run: API, MCP, Python, mock or knowledge search',
  help: 'Inputs the model fills, and responses checked top to bottom. A response can update variables. Not connected → always available.',
  data: () => ({ title: '', name: 'new_tool', description: '', kind: 'mock', consequential: false, parameters: [],
    cases: [{ label: 'Default', conditions: [], match: 'all', when: '', set_state: [], output: '{"ok": true}' }],
    http: { method: 'POST', url: '', headers: [], query: [], body: '{{ args | tojson }}', timeout: 30 },
    code: 'def run(args, state):\n    # args: the inputs the model filled in; state: the variables\n    return {"ok": True}\n', timeout: 20,
    server: { transport: 'http', url: '', headers: [], command: '', args: [], env: [] }, mcp_tool: '',
    output: '', set_state: [] }),
  titleField: false, // a tool is named by its name and display title
  helpFor: (d) => (d.kind === 'knowledge' ? 'The agent searches this base when it needs to. Not connected → always available.' : null),
  // the “where does this apply” line under the box
  scope: ({ node, linked, list }) => {
    const by = linked.filter((n) => ['instruction', 'condition'].includes(n.type))
    const gated = (node.data.gate?.mode || 'always') !== 'always'
    if (by.length) return { text: `${gated ? '🔒 ' : ''}Offered with: ${list(by)}` }
    return gated ? { text: '🔒 Offered only while its gate is open' } : { text: '🌐 Always available' }
  },
}

// A tool's "Offered" setting (gate); nothing shown when it is always offered.
function GateLine({ gate }) {
  const g = gate || {}
  if (g.mode === 'ai') return <Line k="Offered if AI">“{clip(g.condition, 80)}”</Line>
  if (g.mode === 'similarity') return <Line k="Offered if like">“{clip((g.examples || []).filter(Boolean).join(' · '), 80) || '—'}”</Line>
  if (g.mode === 'expression') return <Line k="Offered when">{g.conditions?.length ? <b>{describeRows(g.conditions, g.match)}</b> : <code>{clip(g.expression, 60) || 'always'}</code>}</Line>
  return null
}

function Box(p) {
  const d = p.data
  const kind = d.kind || 'mock'
  const params = d.parameters || []
  const cases = d.cases || []
  const updates = [...new Set([...(kind === 'mock' ? cases.flatMap((c) => c.set_state || []) : d.set_state || [])].map((s) => s.variable).filter(Boolean))]
  return <Shell {...p} def={def} data={{ ...d, title: d.title || d.name }}>
    <Line k="Kind"><span className="tag">{TOOL_KINDS[kind]}</span></Line>
    {d.title && <Line k="Name"><code>{d.name}</code></Line>}
    {d.description && <div className="desc">{clip(d.description, 80)}</div>}
    {params.length > 0 && <Line k="Inputs">{params.map((x) => x.name).join(', ')}</Line>}
    {kind === 'mock' && <Line k="Responses"><ol className="cases">{cases.slice(0, 4).map((c, i) => <li key={i}>{c.label || `Response ${i + 1}`}</li>)}
      {cases.length > 4 && <li className="more">+{cases.length - 4} more</li>}</ol></Line>}
    {kind === 'http' && <Line k={d.http?.method || 'POST'}><code>{clip(d.http?.url, 48) || '—'}</code></Line>}
    {kind === 'mcp' && <Line k="Calls"><code>{d.mcp_tool || d.name}</code> <span className="muted">on {clip(d.server?.transport === 'stdio' ? d.server?.command : d.server?.url, 36) || '—'}</span></Line>}
    {updates.length > 0 && <Line k="Updates">{updates.map((v) => <span key={v} className="pill">{v}</span>)}</Line>}
    <GateLine gate={d.gate} />
    {d.consequential && <span className="tag hi">asks before running</span>}
  </Shell>
}

export default { ...def, Box, Editor }
