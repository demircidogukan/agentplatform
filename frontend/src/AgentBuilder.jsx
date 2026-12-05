import { useState } from 'react'
import { AGENT_DEFS } from './nodes.jsx'
import { describeRows, fieldCatalog, uid } from './logic.js'
import { Examples, Threshold, JText, Conditions } from './Editors.jsx'

// The inside of an agent: a circle with arms (Prompt, Tools, Knowledge, Terms, Facts).
// The prompt is a tree of headings. Each heading may have a condition; a sub-heading counts only while its parent does.
// Stored as the same boxes and edges the engine reads:
//   heading                 = instruction (title, body = "then", "AI decides" = "when")
//   sub-heading             = instruction <- requires <- parent instruction
//   "check variables"       = condition box -> only_when -> instruction
//   tool kept for a heading = instruction -> uses -> tool

const nameOf = (n) => n?.data?.title || n?.data?.name || ''

const COLUMN = { condition: 0, instruction: 320, tool: 640, knowledge: 640, glossary: 960, context_value: 960 }
function positionFor(type, nodes) {
  const x = COLUMN[type] ?? 0
  const below = nodes.filter((n) => Math.abs((n.position?.x ?? 0) - x) < 160).map((n) => (n.position?.y ?? 0) + 220)
  return { x, y: Math.max(0, ...below) }
}

// A Jinja check in words: state.card_status == 'blocked' -> card_status is blocked
function plain(expr) {
  if (!expr?.trim()) return ''
  return expr.trim().replace(/\bstate\./g, '').replace(/\s*==\s*/g, ' is ').replace(/\s*!=\s*/g, ' is not ')
    .replace(/\s*>=\s*/g, ' is at least ').replace(/\s*<=\s*/g, ' is at most ').replace(/\s*>\s*/g, ' is more than ').replace(/\s*<\s*/g, ' is less than ')
    .replace(/\bnot\s+(\w+)/g, '$1 is empty').replace(/['"]/g, '')
}
const condText = (c) => {
  if (c.data.mode === 'ai') return c.data.condition?.trim() ? `AI thinks: ${c.data.condition.trim()}` : ''
  if (c.data.mode === 'similarity') {
    const first = (c.data.examples || []).find((s) => s.trim())
    return first ? `similar to: ${first.trim()}` : ''
  }
  return describeRows(c.data.conditions, c.data.match) || plain(c.data.expression)
}

const Problems = ({ issues }) => issues.map((i, k) => <div key={k} className={i.level === 'error' ? 'ab-err' : 'ab-warn'}>⚠ {i.message}</div>)

// ── the "when" chip of a section and its editor ─────────────────────────────
function WhenEditor({ n, a }) {
  const { condsOf, setData, edit, variables, edges, byId } = a
  const conds = condsOf(n.id)
  const varCond = conds.find((c) => (c.data.mode || 'expression') === 'expression')
  const simCond = conds.find((c) => c.data.mode === 'similarity')
  const aiCond = conds.find((c) => c.data.mode === 'ai')
  const [mode, setMode] = useState(varCond ? 'vars' : simCond ? 'similarity' : n.data.when?.trim() || aiCond ? 'ai' : 'always')

  // Unhook this section's condition boxes, except `keep`; delete the ones nothing else uses.
  const dropConds = (keep) => edit((c) => {
    const mine = conds.filter((x) => x !== keep).map((x) => x.id)
    const es = c.edges.filter((e) => !(mine.includes(e.source) && e.target === n.id))
    const orphan = mine.filter((id) => !es.some((e) => e.source === id || e.target === id))
    return { ...c, nodes: c.nodes.filter((x) => !orphan.includes(x.id)), edges: es }
  })
  const choose = (m) => {
    setMode(m)
    if (m === 'always') { setData(n.id, { when: '' }); dropConds() }
    if (m === 'ai') dropConds(aiCond)
    if (m === 'vars' && varCond) dropConds(varCond)
    if (m === 'similarity' && simCond) dropConds(simCond)
    if ((m === 'vars' && !varCond) || (m === 'similarity' && !simCond)) {
      setData(n.id, { when: '' })
      dropConds()
      const id = uid('condition')
      edit((c) => ({
        ...c,
        nodes: [...c.nodes, { id, type: 'condition', position: positionFor('condition', c.nodes), data: { ...AGENT_DEFS.condition.data(), title: n.data.title || 'Condition', ...(m === 'similarity' ? { mode: 'similarity', examples: [] } : {}) } }],
        edges: [...c.edges, { id: uid('e'), source: id, target: n.id }],
      }))
    }
  }
  const shared = varCond ? edges.filter((e) => e.source === varCond.id && e.target !== n.id && byId[e.target]?.type === 'instruction').map((e) => nameOf(byId[e.target]) || 'untitled') : []
  const aiOnCond = aiCond && !n.data.when
  return <div className="ag-when-ed">
    <div className="seg">
      {[['always', 'Always'], ['vars', 'Check variables'], ['ai', 'AI decides'], ['similarity', 'Similarity']].map(([k, l]) => <button key={k} className={mode === k ? 'on' : ''} onClick={() => choose(k)}>{l}</button>)}
    </div>
    {mode === 'always' && <div className="tiny">This part is always in the prompt{a.parentOf(n.id) ? ', as long as the section above it is' : ''}.</div>}
    {mode === 'ai' && <>
      <input autoFocus value={(aiOnCond ? aiCond.data.condition : n.data.when) || ''} placeholder="the user says their card is lost"
        onChange={(e) => (aiOnCond ? setData(aiCond.id, { condition: e.target.value }) : setData(n.id, { when: e.target.value }))} />
      <div className="tiny">Describe the moment in words. Each message, the AI checks whether it fits.</div>
    </>}
    {mode === 'vars' && varCond && <>
      <Conditions data={{ ...varCond.data, raw: varCond.data.raw ?? (!!varCond.data.expression?.trim() && !varCond.data.conditions?.length) }} onChange={(p) => setData(varCond.id, p)} fields={fieldCatalog(variables)} emptyText="Add a check, e.g. card_status is blocked" />
      {shared.length > 0 && <div className="tiny">The same check is also used by: {shared.join(', ')}</div>}
    </>}
    {mode === 'similarity' && simCond && <>
      <Examples value={simCond.data.examples} onChange={(examples) => setData(simCond.id, { examples })} />
      <div className="tiny">Used when the last message is close to one of these examples.</div>
      <Threshold value={simCond.data.threshold} onChange={(threshold) => setData(simCond.id, { threshold })} />
    </>}
    <div className="row between"><span className="tiny">{mode === 'vars' ? 'Checked in code, no AI cost.' : ''}</span><button className="small" onClick={() => a.setEditing(null)}>Done</button></div>
  </div>
}

function Section({ n, depth, a }) {
  const { childrenOf, setData, add, remove, onEdit, turnOf, editing, setEditing, folded, setFolded, whenOf, variables } = a
  const kids = childrenOf(n.id)
  const open = !folded[n.id]
  const when = whenOf(n)
  const used = turnOf(n)
  return <div className={`ag-sec ${depth ? 'nested' : ''} ${used ? 'lit' : ''}`}>
    <div className="ag-h">
      <button className="ag-fold" onClick={() => setFolded({ ...folded, [n.id]: open })} title={open ? 'Fold' : 'Open'}>{open ? '▾' : '▸'}</button>
      <span className="ag-hash">{'#'.repeat(Math.min(depth + 2, 6))}</span>
      <input className="ag-title" autoFocus={!n.data.title && !n.data.then} value={n.data.title || ''} placeholder="Section title" onChange={(e) => setData(n.id, { title: e.target.value })} />
      <button className={`ag-chip ${when ? 'on' : ''} ${editing === n.id ? 'sel' : ''}`} onClick={() => setEditing(editing === n.id ? null : n.id)} title="When is this part used?">
        {when ? `when ${when}` : 'always'}
      </button>
      {used && <span className="ab-used" title={used}>✓ used</span>}
      <button className="ag-icon" title="Examples, importance, checks" onClick={() => onEdit(n.id)}>⋯</button>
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
  { k: 'prompt', label: 'Prompt', icon: '📝', unit: 'section', x: 17, y: 24 },
  { k: 'tools', label: 'Tools', icon: '🔧', unit: 'tool', x: 83, y: 24 },
  { k: 'knowledge', label: 'Knowledge', icon: '📚', unit: 'source', x: 17, y: 76 },
  { k: 'terms', label: 'Terms', icon: '🔤', unit: 'term', x: 83, y: 76 },
  { k: 'facts', label: 'Facts', icon: '📌', unit: 'fact', x: 50, y: 88 },
]

function Graph({ agent, counts, open, setOpen }) {
  return <div className="ag-graph">
    <svg className="ag-lines" viewBox="0 0 100 100" preserveAspectRatio="none">
      {ARMS.map((r) => <line key={r.k} x1="50" y1="42" x2={r.x} y2={r.y} className={counts[r.k] ? 'on' : 'off'} vectorEffect="non-scaling-stroke" />)}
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

export default function AgentBuilder({ agent, onAgent, canvas, edit, onEdit, selected, issuesOf, agentTurn, kbById, kbs = [], catalog = [], variables }) {
  const { nodes, edges } = canvas
  const [open, setOpen] = useState('prompt')
  const [editing, setEditing] = useState(null)
  const [folded, setFolded] = useState({})
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const of = (type) => nodes.filter((n) => n.type === type)
  const sections = of('instruction'), tools = of('tool'), knowledge = of('knowledge'), glossaries = of('glossary'), facts = of('context_value')

  // Each section sits under the section it requires, or at the top (cycles fall back to the top).
  const parent = {}
  for (const n of sections) parent[n.id] = edges.find((e) => e.target === n.id && byId[e.source]?.type === 'instruction' && (e.data?.kind || 'requires') === 'requires')?.source || null
  const reached = new Set()
  const walk = (id) => { if (reached.has(id)) return; reached.add(id); for (const k of Object.keys(parent)) if (parent[k] === id) walk(k) }
  for (const k of Object.keys(parent)) if (!parent[k]) walk(k)
  for (const k of Object.keys(parent)) if (!reached.has(k)) { parent[k] = null; walk(k) }
  const childrenOf = (id) => sections.filter((n) => parent[n.id] === id)

  // Condition boxes on a section, with the outer conditions they sit under ("and").
  const condsOf = (id) => edges.filter((e) => e.target === id && byId[e.source]?.type === 'condition').map((e) => byId[e.source])
  const whenOf = (n) => {
    const parts = []
    if (n.data.when?.trim()) parts.push(`AI thinks: ${n.data.when.trim()}`)
    const seen = new Set()
    const up = (c) => {
      if (seen.has(c.id)) return
      seen.add(c.id)
      edges.filter((e) => e.target === c.id && byId[e.source]?.type === 'condition').forEach((e) => up(byId[e.source]))
      parts.push(condText(c) || (c.data.mode === 'similarity' ? '… (add an example)' : '… (add a check)'))
    }
    condsOf(n.id).forEach(up)
    return parts.join(' and ')
  }

  const setData = (id, patch) => edit((c) => ({ ...c, nodes: c.nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n)) }))
  const add = (type, link, data = {}, openEditor = false) => {
    const id = uid(type)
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
  const link = (s, t) => edit((c) => ({ ...c, edges: [...c.edges, { id: uid('e'), source: s, target: t }] }))
  const unlink = (s, t) => edit((c) => ({ ...c, edges: c.edges.filter((e) => !(e.source === s && e.target === t)) }))

  const turnOf = (n) => {
    if (!agentTurn) return null
    if (agentTurn.selected[n.id] !== undefined) return 'used in the last test'
    if ((n.type === 'tool' || n.type === 'knowledge') && agentTurn.tools.has(n.data.name)) return 'used in the last test'
    return null
  }

  const a = { edges, byId, childrenOf, condsOf, whenOf, parentOf: (id) => parent[id], setData, add, remove, edit, onEdit, turnOf, editing, setEditing, folded, setFolded, variables, issuesOf }
  const terms = glossaries.flatMap((g) => (g.data.terms || []).filter((t) => t.name))
  const counts = { prompt: sections.length + 1, tools: tools.length, knowledge: knowledge.length, terms: terms.length, facts: facts.length }

  // Which sections a tool is kept for (none = any section may use it).
  const useIn = (t) => {
    const kept = edges.filter((e) => e.target === t.id && ['instruction', 'condition'].includes(byId[e.source]?.type)).map((e) => byId[e.source])
    const free = sections.filter((s) => !kept.includes(s))
    return <div className="ag-use" onClick={(e) => e.stopPropagation()}>
      <span className="muted">{kept.length ? 'Only in:' : 'Any section can use it'}</span>
      {kept.map((s) => <span key={s.id} className="ab-chip">{nameOf(s) || 'untitled'}<button title="Remove" onClick={() => unlink(s.id, t.id)}>×</button></span>)}
      {free.length > 0 && <select className="ab-add-sel" value="" onChange={(e) => e.target.value && link(e.target.value, t.id)}>
        <option value="">+ only in section…</option>
        {free.map((s) => <option key={s.id} value={s.id}>{nameOf(s) || 'untitled'}</option>)}
      </select>}
    </div>
  }
  const card = (n, sub, extra) => <div key={n.id} className={`ab-item ${selected === n.id ? 'active' : ''} ${turnOf(n) ? 'lit' : ''}`} onClick={() => onEdit(n.id)}>
    <div className="ab-item-h"><span>{AGENT_DEFS[n.type].icon}</span><b className="grow">{nameOf(n) || 'Untitled'}</b>
      <button className="x" title="Remove" onClick={(e) => { e.stopPropagation(); remove(n.id, false) }}>×</button></div>
    {sub && <div className="small muted">{sub}</div>}
    {extra}
    <Problems issues={issuesOf(n.id)} />
  </div>

  let panel
  if (open === 'prompt') {
    const top = sections.filter((n) => !parent[n.id])
    panel = <>
      <div className="ag-p-h"><b>Prompt</b><span className="muted small">Write it in parts. Click “always” on a part to use it only in some situations.</span></div>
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
  } else if (open === 'tools') {
    const have = new Set(tools.map((t) => t.data.name))
    const offer = catalog.filter((t) => !have.has(t.data.name))
    panel = <>
      <div className="ag-p-h"><b>Tools</b><span className="muted small">Actions the agent can run. Click one to set it up.</span></div>
      {tools.length > 0 && <div className="ab-grid">{tools.map((t) => card(t, t.data.description || 'Describe what it does', useIn(t)))}</div>}
      {offer.length > 0 && <>
        <div className="ag-lab">Add one used elsewhere in this project</div>
        <div className="ag-pick">{offer.map((t) => <button key={t.data.name} onClick={() => add('tool', null, structuredClone(t.data))} title={t.data.description}>
          <b>+ {t.data.title || t.data.name}</b>{t.data.description && <small>{t.data.description}</small>}</button>)}</div>
      </>}
      <button className="ag-add" onClick={() => add('tool', null, {}, true)}>+ New tool</button>
    </>
  } else if (open === 'knowledge') {
    const linked = (kb) => knowledge.find((k) => k.data.kb_id === kb.id)
    const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
    panel = <>
      <div className="ag-p-h"><b>Knowledge</b><span className="muted small">Documents the agent can search. Tick to connect.</span></div>
      {kbs.length > 0 && <div className="ag-pick">{kbs.map((kb) => {
        const k = linked(kb)
        return <label key={kb.id} className={k ? 'on' : ''}>
          <input type="checkbox" checked={!!k} onChange={() => (k ? remove(k.id, false)
            : add('knowledge', null, { kb_id: kb.id, title: kb.name, name: `search_${slug(kb.name)}`, description: `Search ${kb.name}` }))} />
          <b>{kb.name}</b>
        </label>
      })}</div>}
      {!kbs.length && <div className="ab-empty">No knowledge bases yet. Create one with 📚 Knowledge at the top.</div>}
      {knowledge.length > 0 && <div className="ab-grid">{knowledge.map((k) => card(k, kbById[k.data.kb_id] ? `Searches ${kbById[k.data.kb_id].name}` : 'Pick a knowledge base', useIn(k)))}</div>}
    </>
  } else if (open === 'terms') {
    const g = glossaries[0]
    const list = g?.data.terms || []
    const setTerms = (ts) => setData(g.id, { terms: ts })
    panel = <>
      <div className="ag-p-h"><b>Terms</b><span className="muted small">Words the agent should understand. Added to the prompt when they come up.</span></div>
      {list.map((t, i) => <div key={i} className="ag-kv">
        <input value={t.name || ''} placeholder="FAST" onChange={(e) => setTerms(list.map((x, k) => (k === i ? { ...x, name: e.target.value } : x)))} />
        <input value={t.description || ''} placeholder="Instant money transfer between banks" onChange={(e) => setTerms(list.map((x, k) => (k === i ? { ...x, description: e.target.value } : x)))} />
        <button className="x" title="Remove" onClick={() => setTerms(list.filter((_, k) => k !== i))}>×</button>
      </div>)}
      <button className="ag-add" onClick={() => (g ? setTerms([...list, { name: '', description: '', synonyms: '' }]) : add('glossary'))}>+ Term</button>
    </>
  } else {
    panel = <>
      <div className="ag-p-h"><b>Facts</b><span className="muted small">Always in front of the agent, e.g. today's date or the customer's name.</span></div>
      {facts.map((f) => <div key={f.id} className="ag-kv">
        <input value={f.data.name || ''} placeholder="customer_name" onChange={(e) => setData(f.id, { name: e.target.value, title: e.target.value })} />
        <JText single value={f.data.value || ''} onChange={(v) => setData(f.id, { value: v })} variables={variables} hint={false} placeholder="{{ state.name }}" />
        <button className="x" title="Remove" onClick={() => remove(f.id, false)}>×</button>
      </div>)}
      <button className="ag-add" onClick={() => add('context_value')}>+ Fact</button>
    </>
  }

  return <div className="agent-builder">
    <div className="ag-wrap">
      <Graph agent={agent} counts={counts} open={open} setOpen={(k) => { if (k !== open) onEdit(null); setOpen(k); setEditing(null) }} />
      <div className="ag-panel">{panel}</div>
    </div>
  </div>
}
