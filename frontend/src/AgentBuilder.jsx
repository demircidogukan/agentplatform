import { useState } from 'react'
import { AGENT_DEFS } from './nodes/index.js'
import { condText, fieldCatalog, nextNodeId, toolView, uid } from './logic.js'
import { Examples, Threshold, JText, Conditions, KeepOpen, Words } from './editors/widgets.jsx'

// The inside of an agent: a circle with arms (Prompt, Tools).
// The prompt is a tree of headings. A heading is "always" or has conditions: required ones (all must
// hold) and triggers (any one opens it). A sub-heading counts only while its parent does.
// Stored as the same boxes and edges the engine reads:
//   heading                 = instruction (title, body = "then"; an older "AI decides" trigger = "when")
//   sub-heading             = instruction <- requires <- parent instruction
//   required condition      = condition box -> instruction
//   trigger condition       = condition box -> instruction, edge.data.role = "trigger"
//   tool kept for a heading = instruction -> uses -> tool

const nameOf = (n) => n?.data?.title || n?.data?.name || ''
const iconOf = (n) => (n.data.kind === 'knowledge' ? '📚' : AGENT_DEFS[n.type].icon)

const COLUMN = { condition: 0, instruction: 320, tool: 640 }
function positionFor(type, nodes) {
  const x = COLUMN[type] ?? 0
  const below = nodes.filter((n) => Math.abs((n.position?.x ?? 0) - x) < 160).map((n) => (n.position?.y ?? 0) + 220)
  return { x, y: Math.max(0, ...below) }
}

const Problems = ({ issues }) => issues.map((i, k) => <div key={k} className={i.level === 'error' ? 'ab-err' : 'ab-warn'}>⚠ {i.message}</div>)

// ── the "when" chip of a section and its editor ─────────────────────────────
const MODES = [['expression', 'Check variables'], ['ai', 'AI decides'], ['mention', 'Word mentioned'], ['similarity', 'Similarity']]
const modeOf = (c) => c.data.mode || 'expression'

// One condition of a section: its editor and a remove button.
function CondRow({ label, onRemove, children, note, issues }) {
  return <div className="ag-cond">
    <div className="row between"><b>{label}</b><button className="x" title="Remove this condition" onClick={onRemove}>×</button></div>
    {children}
    {note && <div className="tiny">{note}</div>}
    <Problems issues={issues || []} />
  </div>
}

function CondEditor({ c, a }) {
  const { setData, variables } = a
  const set = (p) => setData(c.id, p)
  if (modeOf(c) === 'ai') return <JText single value={c.data.condition || ''} placeholder="the user says their card is lost" variables={variables} hint={false} onChange={(condition) => set({ condition })} />
  if (modeOf(c) === 'mention') return <Words value={c.data.words} onChange={(words) => set({ words })} />
  if (modeOf(c) === 'similarity') return <>
    <Examples value={c.data.examples} onChange={(examples) => set({ examples })} />
    <Threshold value={c.data.threshold} onChange={(threshold) => set({ threshold })} />
  </>
  return <Conditions data={{ ...c.data, raw: c.data.raw ?? (!!c.data.expression?.trim() && !c.data.conditions?.length) }} onChange={set} fields={fieldCatalog(variables)} emptyText="Add a check, e.g. card_status is blocked" />
}

function WhenEditor({ n, a }) {
  const { condsOf, isTrigger, setData, edit, variables, nodes, edges, byId } = a
  const conds = condsOf(n.id)
  // A trigger written on the section itself (older projects).
  const [hasWhen] = useState(!!n.data.when?.trim())
  const [whenGone, setWhenGone] = useState(false)
  const showWhen = !whenGone && (hasWhen || !!n.data.when?.trim())
  const [picked, setPicked] = useState(false)
  const conditional = picked || conds.length > 0 || showWhen
  const required = conds.filter((c) => !isTrigger(c.id, n.id))
  const triggers = conds.filter((c) => isTrigger(c.id, n.id))

  // Unhook condition boxes from this section; delete the ones nothing else uses.
  const drop = (ids) => edit((c) => {
    const es = c.edges.filter((e) => !(ids.includes(e.source) && e.target === n.id))
    const orphan = ids.filter((id) => !es.some((e) => e.source === id || e.target === id))
    return { ...c, nodes: c.nodes.filter((x) => !orphan.includes(x.id)), edges: es }
  })
  const addCond = (mode, role) => {
    const id = nextNodeId(nodes, 'condition')
    edit((c) => ({
      ...c,
      nodes: [...c.nodes, { id, type: 'condition', position: positionFor('condition', c.nodes), data: { ...AGENT_DEFS.condition.data(), title: n.data.title || 'Condition', mode, ...(mode === 'similarity' ? { examples: [] } : {}), ...(mode === 'mention' ? { words: [] } : {}) } }],
      edges: [...c.edges, { id: uid('e'), source: id, target: n.id, ...(role === 'trigger' ? { data: { role } } : {}) }],
    }))
  }
  const always = () => {
    setPicked(false)
    setWhenGone(true)
    setData(n.id, { when: '' })
    drop(conds.map((c) => c.id))
  }
  const row = (c) => {
    const shared = edges.filter((e) => e.source === c.id && e.target !== n.id && byId[e.target]?.type === 'instruction').map((e) => nameOf(byId[e.target]) || 'untitled')
    const upper = condsOf(c.id).map((x) => condText(x) || nameOf(x))
    const note = [upper.length && `Counts only while: ${upper.join(' and ')}`, shared.length && `Also used by: ${shared.join(', ')}`].filter(Boolean).join(' · ')
    return <CondRow key={c.id} label={MODES.find(([k]) => k === modeOf(c))?.[1]} onRemove={() => drop([c.id])} note={note} issues={a.issuesOf(c.id)}><CondEditor c={c} a={a} /></CondRow>
  }
  const adders = (role) => <div className="row wrap">{MODES.map(([k, l]) => <button key={k} className="ag-add" onClick={() => addCond(k, role)}>+ {l}</button>)}</div>
  const hasTriggers = triggers.length > 0 || showWhen
  return <div className="ag-when-ed">
    <div className="seg">
      <button className={conditional ? '' : 'on'} onClick={always}>Always</button>
      <button className={conditional ? 'on' : ''} onClick={() => setPicked(true)}>Conditional</button>
    </div>
    {!conditional && <div className="tiny">This part is always in the prompt{a.parentOf(n.id) ? ', as long as the section above it is' : ''}.</div>}
    {conditional && <>
      <div className="ag-group required">
        <div className="ag-group-h"><b>🔒 Required</b><span>All must be true, or this part is never used</span></div>
        {required.map(row)}
        {adders('required')}
      </div>
      <div className="ag-group triggers">
        <div className="ag-group-h"><b>⚡ Triggers</b><span>Any one opens it. None = open whenever Required holds</span></div>
        {showWhen && <CondRow label="AI decides" onRemove={() => { setWhenGone(true); setData(n.id, { when: '' }) }}>
          <JText single value={n.data.when || ''} placeholder="the user says their card is lost" variables={variables} hint={false} onChange={(when) => { setWhenGone(false); setData(n.id, { when }) }} />
        </CondRow>}
        {triggers.map(row)}
        {adders('trigger')}
        {hasTriggers && <KeepOpen data={n.data} onChange={(p) => setData(n.id, p)} />}
      </div>
    </>}
    <div className="row between"><span className="tiny">Check variables and Word mentioned are code (no AI cost); AI decides and Similarity call a model.</span><button className="small" onClick={() => a.setEditing(null)}>Done</button></div>
  </div>
}

function Section({ n, depth, a }) {
  const { childrenOf, setData, add, remove, turnOf, editing, setEditing, folded, setFolded, whenOf, variables } = a
  const kids = childrenOf(n.id)
  const open = !folded[n.id]
  const when = whenOf(n)
  const used = turnOf(n)
  return <div className={`ag-sec ${depth ? 'nested' : ''} ${used ? 'lit' : ''}`}>
    <div className="ag-h">
      <button className="ag-fold" onClick={() => setFolded({ ...folded, [n.id]: open })} title={open ? 'Fold' : 'Open'}>{open ? '▾' : '▸'}</button>
      <span className="ag-hash">{'#'.repeat(Math.min(depth + 2, 6))}</span>
      <input className="ag-title" autoFocus={!n.data.title && !n.data.then} value={n.data.title || ''} placeholder="Section title" onChange={(e) => setData(n.id, { title: e.target.value })} />
      <button className={`ag-chip ${when ? 'on' : ''} ${editing === n.id ? 'sel' : ''}`} onClick={() => setEditing(editing === n.id ? null : n.id)} title={when ? `when ${when}` : 'When is this part used?'}>
        <span>{when ? `when ${when}` : 'always'}</span>
      </button>
      {used && <span className="ab-used" title={used}>✓ used</span>}
      <button className="ag-icon" title="Delete section" onClick={() => remove(n.id)}>×</button>
    </div>
    {editing === n.id && <WhenEditor n={n} a={a} />}
    {open && <div className="ag-body">
      <JText rows={2} value={n.data.then || ''} onChange={(v) => setData(n.id, { then: v })} variables={variables} hint={false}
        placeholder="What the agent should do here, e.g. Ask which card, then block it." />
      <Problems issues={a.issuesOf(n.id)} />
      {kids.map((c) => <Section key={c.id} n={c} depth={depth + 1} a={a} />)}
      <button className="ag-add nested" onClick={() => add('instruction', { from: n.id, kind: 'requires' })}>+ Sub-section</button>
    </div>}
  </div>
}

// ── the agent and its arms ───────────────────────────────────────────────────
const ARMS = [
  { k: 'prompt', label: 'Prompt', icon: '📝', unit: 'section', x: 17, y: 50 },
  { k: 'tools', label: 'Tools', icon: '🔧', unit: 'tool', x: 83, y: 50 },
]

function Graph({ agent, counts, open, setOpen }) {
  return <div className="ag-graph">
    <svg className="ag-lines" viewBox="0 0 100 100" preserveAspectRatio="none">
      {ARMS.map((r) => <line key={r.k} x1="50" y1="50" x2={r.x} y2={r.y} className={counts[r.k] ? 'on' : 'off'} vectorEffect="non-scaling-stroke" />)}
    </svg>
    <div className="ag-core"><span>🤖</span><b>{agent.data.title || 'Agent'}</b></div>
    {ARMS.map((r) => {
      const n = counts[r.k]
      return <button key={r.k} className={`ag-arm ${n ? 'on' : 'ghost'} ${open === r.k ? 'sel' : ''}`} style={{ left: `${r.x}%`, top: `${r.y}%` }} onClick={() => setOpen(r.k)}>
        <span className="ag-arm-i">{n ? r.icon : '+'}</span>
        <span><b>{r.label}</b><small>{n ? `${n} ${r.unit}${n === 1 ? '' : 's'}` : 'add'}</small></span>
      </button>
    })}
  </div>
}

const GATE_LABEL = { expression: 'variables', ai: 'AI decides', similarity: 'similarity' }

// `part` = 'prompt' or 'tools' when one slice of the Agent box was clicked: only that list shows.
export default function AgentBuilder({ part = null, onPreview, agent, onAgent, canvas, edit, onEdit, selected, issuesOf, agentTurn, kbById, kbs = [], catalog = [], variables }) {
  const { nodes, edges } = canvas
  const [open, setOpen] = useState(part || 'prompt')
  const whole = !part  // opened from the ring: only the part clicked
  const [editing, setEditing] = useState(null)
  const [folded, setFolded] = useState({})
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const of = (type) => nodes.filter((n) => n.type === type)
  const sections = of('instruction'), tools = of('tool')

  // Each section sits under the section it requires, or at the top (cycles fall back to the top).
  const parent = {}
  for (const n of sections) parent[n.id] = edges.find((e) => e.target === n.id && byId[e.source]?.type === 'instruction' && (e.data?.kind || 'requires') === 'requires')?.source || null
  const reached = new Set()
  const walk = (id) => { if (reached.has(id)) return; reached.add(id); for (const k of Object.keys(parent)) if (parent[k] === id) walk(k) }
  for (const k of Object.keys(parent)) if (!parent[k]) walk(k)
  for (const k of Object.keys(parent)) if (!reached.has(k)) { parent[k] = null; walk(k) }
  const childrenOf = (id) => sections.filter((n) => parent[n.id] === id)

  // Condition boxes on a section, required or triggers; each with the outer conditions it sits under.
  const condsOf = (id) => edges.filter((e) => e.target === id && byId[e.source]?.type === 'condition').map((e) => byId[e.source])
  const isTrigger = (cond, id) => edges.some((e) => e.source === cond && e.target === id && e.data?.role === 'trigger')
  const whenOf = (n) => {
    const seen = new Set()
    const words = (c) => {
      if (seen.has(c.id)) return []
      seen.add(c.id)
      return [...condsOf(c.id).flatMap(words), condText(c) || { similarity: '… (add an example)', ai: '… (describe the situation)', mention: '… (add a word)' }[modeOf(c)] || '… (add a check)']
    }
    const required = condsOf(n.id).filter((c) => !isTrigger(c.id, n.id)).flatMap(words)
    const triggers = [
      ...(n.data.when?.trim() ? [`AI thinks: ${n.data.when.trim()}`] : []),
      ...condsOf(n.id).filter((c) => isTrigger(c.id, n.id)).map((c) => words(c).join(' and ')),
    ]
    const any = triggers.join(' or ')
    return [...required, ...(any ? [required.length && triggers.length > 1 ? `(${any})` : any] : [])].join(' and ')
  }

  const setData = (id, patch) => edit((c) => ({ ...c, nodes: c.nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n)) }))
  const add = (type, link, data = {}, openEditor = false) => {
    const id = nextNodeId(nodes, type)
    edit((c) => ({
      ...c,
      nodes: [...c.nodes, { id, type, position: positionFor(type, c.nodes), data: { ...AGENT_DEFS[type].data(), ...(type === 'instruction' ? { title: '' } : {}), ...data } }],
      edges: link ? [...c.edges, { id: uid('e'), source: link.from, target: id, ...(link.kind ? { data: { kind: link.kind } } : {}) }] : c.edges,
    }))
    if (link?.from) setFolded((f) => ({ ...f, [link.from]: false }))
    if (openEditor) onEdit(id)
    return id
  }
  // Deleting a section also deletes the condition boxes only it used; sub-sections move up.
  const remove = (id, ask = true) => {
    const n = byId[id]
    const kids = sections.filter((x) => parent[x.id] === id).length
    if (ask && !confirm(`Delete “${nameOf(n) || 'this section'}”?${kids ? ' Its sub-sections move up a level.' : ''}`)) return
    const own = n.type === 'instruction' ? condsOf(id).filter((c) => !edges.some((e) => e.source === c.id && e.target !== id)).map((c) => c.id) : []
    const gone = [id, ...own]
    edit((c) => ({ ...c, nodes: c.nodes.filter((x) => !gone.includes(x.id)), edges: c.edges.filter((e) => !gone.includes(e.source) && !gone.includes(e.target)) }))
  }

  const turnOf = (n) => {
    if (!agentTurn) return null
    if (agentTurn.selected[n.id] !== undefined) return 'used in the last test'
    if (n.type === 'tool' && agentTurn.tools.has(toolView(n.data, kbById).name)) return 'used in the last test'
    return null
  }

  const a = { nodes, edges, byId, childrenOf, condsOf, isTrigger, whenOf, parentOf: (id) => parent[id], setData, add, remove, edit, turnOf, editing, setEditing, folded, setFolded, variables, issuesOf }
  const counts = { prompt: sections.length + 1, tools: tools.length }

  // When a tool is offered: its gate and the sections it is kept for. Set in the tool's
  // editor ("Offered to the model"); shown here read-only.
  const useIn = (t) => {
    const isRule = (n) => ['instruction', 'condition'].includes(n?.type)
    const kept = edges.filter((e) => (e.target === t.id && isRule(byId[e.source])) || (e.source === t.id && isRule(byId[e.target])))
      .map((e) => byId[e.source === t.id ? e.target : e.source])
    const mode = t.data.gate?.mode || 'always'
    if (GATE_LABEL[mode]) return <div className="ag-use"><span className="ab-chip" title="Offered only while this holds">🔒 {GATE_LABEL[mode]}</span></div>
    if (mode === 'section' || kept.length) return <div className="ag-use">
      <span className="muted">In sections:</span>
      {kept.length ? kept.map((s) => <span key={s.id} className="ab-chip">{nameOf(s) || 'untitled'}</span>) : <span className="warn small">none picked</span>}
    </div>
    return <div className="ag-use"><span className="muted">Always offered</span></div>
  }
  const card = (n, sub, extra) => <div key={n.id} className={`ab-item ${n.data.kind === 'knowledge' ? 'kb' : ''} ${selected === n.id ? 'active' : ''} ${turnOf(n) ? 'lit' : ''}`} onClick={() => onEdit(n.id)}>
    <div className="ab-item-h"><span>{iconOf(n)}</span><b className="grow">{nameOf(n) || 'Untitled'}</b>
      <button className="x" title="Remove" onClick={(e) => { e.stopPropagation(); remove(n.id, false) }}>×</button></div>
    {sub && <div className="small muted">{sub}</div>}
    {extra}
    <Problems issues={issuesOf(n.id)} />
  </div>

  let panel
  if (open === 'prompt') {
    const top = sections.filter((n) => !parent[n.id])
    panel = <>
      <div className="ag-p-h"><b>Prompt</b>
        <button className="ag-preview" onClick={onPreview} title="Type a message and see the prompt it gives">👁 Preview prompt</button></div>
      <div className="ag-sec">
        <div className="ag-h"><span className="ag-fold" /><span className="ag-hash">#</span><span className="ag-title fixed">Role</span><span className="ag-chip fixed">always</span></div>
        <div className="ag-body">
          <JText rows={2} value={agent.data.description || ''} onChange={(v) => onAgent({ description: v })} variables={variables} hint={false}
            placeholder="You are the bank's card support assistant. You are polite and keep answers short." />
        </div>
      </div>
      {top.map((n) => <Section key={n.id} n={n} depth={0} a={a} />)}
      <button className="ag-add" onClick={() => add('instruction')}>+ Section</button>
    </>
  } else {
    const views = tools.map((t) => ({ ...t, data: toolView(t.data, kbById) }))
    const have = new Set(views.map((t) => t.data.name))
    const offer = catalog.filter((t) => !have.has(t.data.name))
    const added = new Set(tools.filter((t) => t.data.kind === 'knowledge').map((t) => t.data.kb_id))
    const bases = kbs.filter((kb) => !added.has(kb.id))
    panel = <>
      <div className="ag-p-h"><b>Tools</b><span className="muted small">Actions the agent can run. Click one to set it up.</span></div>
      <div className="ag-lab">Available</div>
      <div className="ag-pick">
        {bases.map((kb) => <button key={kb.id} className="kb" onClick={() => add('tool', null, { kind: 'knowledge', kb_id: kb.id, name: '', description: '', top_k: null, threshold: null })} title={kb.description}>
          <b>+ 📚 {kb.name}</b><small>{kb.description || kb.tool_name}</small></button>)}
        {offer.map((t) => <button key={t.data.name} onClick={() => add('tool', null, structuredClone(t.data))} title={t.data.description}>
          <b>+ 🔧 {t.data.title || t.data.name}</b>{t.data.description && <small>{t.data.description}</small>}</button>)}
        <button onClick={() => add('tool', null, {}, true)}><b>+ New tool</b><small>API, MCP, Python or mock</small></button>
      </div>
      <div className="ag-lab">Selected ({views.length})</div>
      {views.length > 0 ? <div className="ab-grid">{views.map((t) => card(t, t.data.description || (t.data.kind === 'knowledge' ? 'Say when to search it in 📚 Knowledge' : 'Describe what it does'), useIn(t)))}</div>
        : <div className="tiny">No tools yet. Add one from the row above.</div>}
    </>
  }

  return <div className="agent-builder">
    <div className="ag-wrap">
      {whole ? <Graph agent={agent} counts={counts} open={open} setOpen={(k) => { if (k !== open) onEdit(null); setOpen(k); setEditing(null) }} />
        : null}
      <div className="ag-panel">{panel}</div>
    </div>
  </div>
}
