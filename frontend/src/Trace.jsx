import { useState } from 'react'

// One turn as a tree of steps, like Langfuse: each flow box, with what happened inside it in time order.
// Every row looks the same: type · name · when · how long. Click a row to see its details.

const secs = (ms) => (ms == null ? '' : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`)
const short = (s, n = 120) => (s && s.length > n ? s.slice(0, n) + '…' : s)
const shortModel = (m) => (m || '').split('/').pop()
const pretty = (v) => {
  if (v == null) return ''
  if (typeof v !== 'string') return JSON.stringify(v, null, 2)
  try { return JSON.stringify(JSON.parse(v), null, 2) } catch { return v }
}

// What each engine model call is for.
const CALLS = {
  reply: 'Write the reply', router: 'Choose a path', llm_call: 'LLM call',
  'relevance_check.batch': 'Check which instructions fit', relevance_check: 'Check which instructions fit',
  checker: 'Check the reply', review: 'Check the reply', summarizer: 'Summarize older messages', enrichment: 'Prepare instruction examples', progress: 'Write a progress message', progress_message: 'Write a progress message',
}
export const callName = (route) => CALLS[route]
  || (route?.startsWith('embedding') ? 'Embed text for similarity search' : route?.startsWith('relevance') ? 'Check which instructions fit' : route || 'Model call')

const TYPE = { box: 'STEP', llm: 'LLM', embed: 'EMBED', tool: 'TOOL', kb: 'SEARCH', event: 'EVENT', error: 'ERROR' }

// Engine decisions in plain words: a title, plus detail rows [label, text].
export function describe(t, titleOf) {
  const names = (xs) => (xs || []).map((x) => titleOf(x.instruction || x))
  switch (t.stage || t.event) {
    case 'route': return { name: `Took the path “${t.label || t.route}”`, rows: t.why ? [['Why', t.why]] : [] }
    case 'selection.plan': {
      const rule = names(t.predicate), sem = names(t.semantic), llm = names(t.llm_check)
      const n = new Set([...rule, ...sem, ...llm]).size
      return {
        name: n ? `Picked ${n} instruction${n === 1 ? '' : 's'} to consider` : 'No instruction to consider',
        rows: [rule.length && ['On by its condition', rule.join(', ')], sem.length && ['Match by similarity', sem.join(', ')],
          llm.length && ['Asked the AI', llm.join(', ')]].filter(Boolean),
        note: 'Instructions are narrowed down first, so only the likely ones are checked.',
      }
    }
    case 'selection.semantic': {
      const rs = t.results || []
      if (!rs.length) return null
      return { name: 'Similarity search over instructions', rows: rs.map((r) => [titleOf(r.instruction), `${r.relevant ? 'close match' : 'not close'} · score ${r.score}`]) }
    }
    case 'selection.checked': {
      const rs = t.results || []
      const yes = rs.filter((r) => r.relevant).length
      return {
        name: `AI decided ${yes} of ${rs.length} fit${rs.length === 1 ? 's' : ''}`,
        rows: rs.map((r) => [titleOf(r.instruction), `${r.relevant ? 'fits' : 'does not fit'} · ${Math.round((r.score || 0) * 100)}% sure`]),
      }
    }
    case 'selection.resolved': {
      const sel = t.selected || []
      return { name: sel.length ? `Following: ${names(sel).join(', ')}` : 'No instruction applies', rows: sel.map((s) => [titleOf(s.instruction), s.why || s.by || '']) }
    }
    case 'tools.selected': {
      const ts = t.turn_tools || []
      return { name: ts.length ? `Tools it may use: ${ts.join(', ')}` : 'No tools this turn', rows: [] }
    }
    case 'reply.step': return t.step > 1 ? { name: `Reply round ${t.step} (after tool results)`, rows: [] } : null
    case 'glossary': {
      const terms = (t.terms || []).map((x) => (typeof x === 'string' ? x : x.name || x.term)).filter(Boolean)
      return terms.length ? { name: `Added ${terms.length} glossary term${terms.length === 1 ? '' : 's'}`, rows: [['Terms', terms.join(', ')]] } : null
    }
    case 'skipped': return { name: `Skipped: ${t.reason}`, rows: [] }
    case 'check': return { name: t.passed ? `${t.kind || 'Reply'} check passed` : `${t.kind || 'Reply'} check asked for a retry`, rows: t.notes ? [['Notes', t.notes]] : [] }
    case 'warning': return { name: `Problem in ${t.where || 'a step'} (continued anyway)`, rows: [['Error', t.error || '']] }
    case 'selection.recheck': return { name: 'Re-checked instructions after the tool call', rows: [['After', (t.after_tools || []).join(', ')], ['Checked', names(t.instructions).join(', ')]] }
    case 'progress_message.suppressed': return { name: 'Progress message not shown', rows: [['Text', t.text || '']] }
    case 'summary.done': return { name: `Summarized ${t.removed_messages} older messages`, rows: [['Summary', t.summary || '']] }
    case 'enrich': return t.cached ? null : { name: `Prepared examples for ${titleOf(t.instruction)}`, rows: [] }
    case 'active_set.pruned': return (t.evicted || []).length ? { name: `Dropped ${names(t.evicted).join(', ')} (no longer relevant)`, rows: [] } : null
    // Internal bookkeeping with nothing to decide.
    case 'prepared': case 'summary.check': case 'status': case 'model_call': case 'knowledge': case 'node_output': return null
    default: return { name: t.stage || t.event, rows: [] }
  }
}

function Row({ s, depth, total, open, toggle, kids, folded, fold }) {
  const timed = s.ms != null && s.kind !== 'event'
  const start = s.start ?? s.end
  return <div className={`tr-row ${open ? 'open' : ''} ${s.failed ? 'bad' : ''}`} onClick={toggle}>
    <span className="tr-name" style={{ paddingLeft: depth * 14 }}>
      {kids ? <button className="tr-fold" onClick={(e) => { e.stopPropagation(); fold() }}>{folded ? '▸' : '▾'}</button> : <i className="tr-fold" />}
      <span className="tr-type">{TYPE[s.kind]}</span>
      <span className="tr-title">{s.name}{s.model && <small className="tr-sub">{shortModel(s.model)}</small>}</span>
    </span>
    <span className="tr-bar">{timed
      ? <i style={{ left: `${(start / total) * 100}%`, width: `${Math.max((s.ms / total) * 100, 1)}%` }} />
      : <b style={{ left: `${(start / total) * 100}%` }} />}</span>
    <span className="tr-ms">{timed ? secs(s.ms) : ''}</span>
  </div>
}

function Detail({ s }) {
  const [raw, setRaw] = useState(false)
  const facts = [
    s.model && ['Model', s.model], s.tokens && ['Tokens', s.tokens], s.ms != null && s.kind !== 'event' && ['Took', secs(s.ms)],
    ['At', `${secs(s.start ?? s.end)} after the message`],
  ].filter(Boolean)
  return <div className="tr-detail">
    {s.note && <p className="muted">{s.note}</p>}
    {s.rows?.length > 0 && <dl>{s.rows.map(([k, v], i) => <div key={i}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
    {s.input != null && <><div className="tr-lab">Input</div><pre>{pretty(s.input)}</pre></>}
    {s.output != null && <><div className="tr-lab">Output</div><pre>{pretty(s.output)}</pre></>}
    <dl className="tr-facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    {s.raw && <button className="link small" onClick={() => setRaw(!raw)}>{raw ? 'Hide' : 'Show'} raw data</button>}
    {raw && <pre>{JSON.stringify(s.raw, null, 2)}</pre>}
  </div>
}

export default function TraceView({ turn, ms, titleOf }) {
  const [open, setOpen] = useState(null)
  const [folded, setFolded] = useState({})
  const spans = turn.spans.map((s, i) => ({ ...s, i, start: Math.max(0, s.end - (s.kind === 'event' ? 0 : s.ms || 0)) }))
  const total = Math.max(ms || 0, ...spans.map((s) => s.end), 1)
  const boxes = spans.filter((s) => s.kind === 'box').sort((a, b) => (a.order ?? a.start) - (b.order ?? b.start))
  const boxIds = new Set(boxes.map((b) => b.node))
  const children = (b) => spans.filter((s) => s.kind !== 'box' && s.node === b.node).sort((a, c) => a.end - c.end)
  const loose = spans.filter((s) => s.kind !== 'box' && !boxIds.has(s.node))
  const top = [...boxes, ...loose]
  const llm = spans.filter((s) => s.kind === 'llm').length, tools = spans.filter((s) => s.kind === 'tool').length

  const row = (s, depth, kids = []) => [
    <Row key={s.i} s={s} depth={depth} total={total} open={open === s.i} toggle={() => setOpen(open === s.i ? null : s.i)}
      kids={kids.length > 0} folded={folded[s.i]} fold={() => setFolded({ ...folded, [s.i]: !folded[s.i] })} />,
    open === s.i && <Detail key={`d${s.i}`} s={s} />,
    ...(folded[s.i] ? [] : kids.flatMap((c) => row(c, depth + 1))),
  ]

  return <details className="trace-box">
    <summary>
      <span>Trace</span><b>{secs(ms)}</b>
      {turn.firstWord != null && <span>first word {secs(turn.firstWord)}</span>}
      <span>{llm} LLM call{llm === 1 ? '' : 's'}</span>
      {tools > 0 && <span>{tools} tool call{tools === 1 ? '' : 's'}</span>}
    </summary>
    <div className="tr-list">
      <div className="tr-row tr-head"><span>Step · click for details</span><span>Timeline</span><span>Time</span></div>
      {top.flatMap((s) => row(s, 0, s.kind === 'box' ? children(s) : []))}
    </div>
  </details>
}
