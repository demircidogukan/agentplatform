import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import Markdown from './Markdown.jsx'
import { USER_MESSAGE, condText, variablesOf } from './logic.js'
import { toSaved } from './studio/document.js'

// "What would the model be sent?" for one agent: type a message, tick the conditions you want
// and read the prompt, built by the engine's own code without calling any model. Only "Word
// mentioned" is checked from the message; every other condition holds only when ticked here.

const memory = new Map() // inputs survive closing the dialog (until the page reloads)
const BLANK = { message: '', state: {}, assume: {} }

const titleOf = (n) => n?.data?.title || 'untitled'

// Every yes/no the sections depend on: condition boxes, and a section's own "AI decides" text.
function checksOf(canvas) {
  const byId = Object.fromEntries(canvas.nodes.map((n) => [n.id, n]))
  const isRule = (n) => n?.type === 'instruction' || n?.type === 'condition'
  const sectionsUnder = (id, seen = new Set()) => canvas.edges.filter((e) => e.source === id && isRule(byId[e.target]) && !seen.has(e.target))
    .flatMap((e) => { seen.add(e.target); return byId[e.target].type === 'instruction' ? [titleOf(byId[e.target])] : sectionsUnder(e.target, seen) })
  const conditions = canvas.nodes.filter((n) => n.type === 'condition')
    .map((n) => ({ id: n.id, kind: n.data.mode || 'expression', text: condText(n) || titleOf(n), sections: [...new Set(sectionsUnder(n.id))] }))
    .filter((c) => c.sections.length)
  const own = canvas.nodes.filter((n) => n.type === 'instruction' && n.data.when?.trim())
    .map((n) => ({ id: n.id, kind: 'ai', text: `AI thinks: ${n.data.when.trim()}`, sections: [titleOf(n)] }))
  // Word checks first: they are what a typed message changes.
  return [...conditions, ...own].sort((a, b) => (a.kind === 'mention' ? 0 : 1) - (b.kind === 'mention' ? 0 : 1))
}

// Sections that are in every prompt: no condition of their own, and none above them.
function alwaysOf(canvas) {
  const byId = Object.fromEntries(canvas.nodes.map((n) => [n.id, n]))
  const always = (n, seen = new Set()) => !seen.has(n.id) && !n.data.when?.trim() && canvas.edges.filter((e) => e.target === n.id).every((e) => {
    const from = byId[e.source]
    if (from?.type === 'instruction') return always(from, seen.add(n.id))
    return from?.type !== 'condition'
  })
  return canvas.nodes.filter((n) => n.type === 'instruction' && always(n))
}

export default function PromptPreview({ project, agentId, onClose }) {
  const agent = project.flow.nodes.find((n) => n.id === agentId)
  const canvas = agent?.data.canvas || { nodes: [], edges: [] }
  const key = `${project.id}/${agentId}`
  const [input, setInput] = useState(() => memory.get(key) || BLANK)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [raw, setRaw] = useState(false)
  const [tab, setTab] = useState('conditions') // left side: conditions | variables
  const latest = useRef(0)
  const set = (patch) => setInput((x) => { const next = { ...x, ...patch }; memory.set(key, next); return next })
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const variables = variablesOf(project).filter((v) => v.name !== USER_MESSAGE.name)
  const checks = checksOf(canvas)
  const fixed = alwaysOf(canvas)
  const sections = canvas.nodes.filter((n) => n.type === 'instruction')
  const titles = Object.fromEntries(sections.map((n) => [n.id, titleOf(n)]))

  // No model is called, so the prompt is simply rebuilt as you type and tick.
  useEffect(() => {
    const turn = ++latest.current
    const timer = setTimeout(async () => {
      const state = Object.fromEntries(Object.entries(input.state).filter(([k, v]) => v !== '' && variables.some((x) => x.name === k)))
      // Word checks run on the message unless ticked; every other condition is exactly its tick.
      const assume = Object.fromEntries(checks.filter((c) => c.kind !== 'mention' || input.assume[c.id]).map((c) => [c.id, !!input.assume[c.id]]))
      try {
        const out = await api.preview(project.id, agentId, { project: toSaved(project), message: input.message, state, assume })
        if (turn === latest.current) { setData(out); setError('') }
      } catch (e) {
        if (turn === latest.current) { setError(e.message); setData(null) }
      }
    }, 250)
    return () => clearTimeout(timer)
  }, [input]) // eslint-disable-line react-hooks/exhaustive-deps

  const full = data ? data.system.join('\n\n') : ''
  // Only word checks say something the tick does not: whether the message has the word.
  const found = (c) => {
    if (c.kind !== 'mention' || input.assume[c.id]) return null
    return data?.matched[c.id] ? <small className="pv-yes">✓ found “{data.matched[c.id]}” in the message</small> : <small>word not in the message</small>
  }

  const ticked = checks.filter((c) => input.assume[c.id]).length
  const changed = variables.filter((v) => (input.state[v.name] ?? '') !== '').length

  return <div className="modal-bg" onClick={onClose}>
    <div className="modal preview" onClick={(e) => e.stopPropagation()}>
      <div className="modal-h"><b>👁 Prompt preview · {agent?.data.title || 'Agent'}</b><button className="x big" onClick={onClose}>×</button></div>
      <div className="modal-b pv">
        <div className="pv-in">
          <label className="field"><span>User message</span>
            <textarea rows={2} autoFocus value={input.message} placeholder="Type what the user says" onChange={(e) => set({ message: e.target.value })} /></label>

          <div className="seg pv-tabs">
            <button className={tab === 'conditions' ? 'on' : ''} onClick={() => setTab('conditions')}>Conditions{ticked > 0 && ` · ${ticked}`}</button>
            <button className={tab === 'variables' ? 'on' : ''} onClick={() => setTab('variables')}>Variables{changed > 0 && ` · ${changed}`}</button>
          </div>

          {tab === 'conditions' && <>
            <div className="tiny">{checks.length ? 'Tick the ones that should be true. Only words are found in the message by themselves.' : 'This agent has no conditions.'}</div>
            {fixed.map((n) => <label key={n.id} className="pv-check fixed" title="Always in the prompt, can't be turned off">
              <input type="checkbox" checked disabled />
              <span className="pv-check-t"><span title={titleOf(n)}>{titleOf(n)}</span><small>always</small></span>
            </label>)}
            {checks.map((c) => <label key={c.id} className="pv-check">
              <input type="checkbox" checked={!!input.assume[c.id]} onChange={(e) => set({ assume: { ...input.assume, [c.id]: e.target.checked } })} />
              <span className="pv-check-t"><span title={c.text}>{c.text}</span><small title={c.sections.join(', ')}>→ {c.sections.slice(0, 2).join(', ')}{c.sections.length > 2 ? ` +${c.sections.length - 2}` : ''}</small>{found(c)}</span>
            </label>)}
          </>}

          {tab === 'variables' && <>
            <div className="tiny">{variables.length ? 'An empty box keeps the start value (shown in grey).' : 'This project has no variables.'}</div>
            {variables.map((v) => {
              const val = input.state[v.name] ?? ''
              const put = (x) => set({ state: { ...input.state, [v.name]: x } })
              return <label key={v.name} className={`pv-var ${val !== '' ? 'on' : ''}`}><span title={v.description || v.name}>{v.name}</span>
                {v.type === 'boolean'
                  ? <select value={val} onChange={(e) => put(e.target.value)}><option value="">{String(v.default || false)}</option><option value="true">true</option><option value="false">false</option></select>
                  : <input value={val} placeholder={String(v.default ?? '') || 'empty'} onChange={(e) => put(e.target.value)} />}
              </label>
            })}
          </>}
        </div>

        <div className="pv-out">
          {error && <div className="ab-err">⚠ {error}</div>}
          {data && <>
            {data.warnings.map((w, i) => <div key={i} className="ab-warn">⚠ {w}</div>)}
            <div className="pv-sum">
              {sections.map((n) => <span key={n.id} className={`pv-tag ${data.in_play.includes(n.id) ? 'on' : ''}`} title={data.in_play.includes(n.id) ? 'In the prompt' : 'Left out'}>{data.in_play.includes(n.id) ? '✓' : '✗'} {titleOf(n)}</span>)}
            </div>
            <div className="small muted">Tools offered: {data.tools.length ? data.tools.join(', ') : 'none'}
              {data.tools_decided_by_model.length > 0 && ` · decided by AI at run time: ${data.tools_decided_by_model.join(', ')}`}</div>
            {data.user_message !== input.message && <div className="small muted">User message the model reads: {data.user_message || '(none)'}</div>}
            <div className="row between"><div className="seg">
              <button className={raw ? '' : 'on'} onClick={() => setRaw(false)}>Readable</button>
              <button className={raw ? 'on' : ''} onClick={() => setRaw(true)}>Raw</button>
            </div><button className="small" onClick={() => navigator.clipboard.writeText(full)}>Copy</button></div>
            {raw ? <pre className="pv-raw">{full}</pre> : data.system.map((part, i) => <div key={i} className="pv-part">
              <div className="pv-part-h">{i === 0 ? 'System prompt' : 'Added for this step'}</div>
              <Markdown text={part} titleOf={(id) => titles[id] || id} />
            </div>)}
          </>}
        </div>
      </div>
      <div className="modal-f">
        <span className="tiny grow">No AI is called. Uses what is on screen, saved or not.</span>
        <button onClick={() => { memory.delete(key); setInput(BLANK) }}>Clear</button>
      </div>
    </div>
  </div>
}
