import { useState } from 'react'
import { USER_MESSAGE } from './logic.js'

const show = (v) => (v === '' || v == null ? '—' : typeof v === 'string' ? v : JSON.stringify(v))

// Define the conversation's state variables (name, type, starting value).
function VariablesEditor({ variables, setVariables }) {
  const [open, setOpen] = useState(null)
  const set = (i, patch) => setVariables(variables.map((v, j) => (j === i ? { ...v, ...patch } : v)))
  return <div className="vars">
    {variables.map((v, i) => <div key={i} className={`var ${open === i ? 'open' : ''}`}>
      <div className="var-h" onClick={() => setOpen(open === i ? null : i)}>
        <span className="mono">{v.name}</span><span className="muted small">= {v.default === '' || v.default == null ? '—' : String(v.default)}</span>
      </div>
      {open === i && <div className="var-b">
        <input className="mono" value={v.name} placeholder="name" onChange={(e) => set(i, { name: e.target.value.replace(/[^A-Za-z0-9_]/g, '_') })} />
        <select value={v.type} onChange={(e) => set(i, { type: e.target.value })}>
          <option value="string">Text</option><option value="integer">Whole number</option><option value="number">Decimal</option>
          <option value="boolean">Yes / No</option><option value="json">JSON</option>
        </select>
        <input value={v.default ?? ''} placeholder="starting value" onChange={(e) => set(i, { default: e.target.value })} />
        <input value={v.description || ''} placeholder="what it means (optional)" onChange={(e) => set(i, { description: e.target.value })} />
        <button className="link danger" onClick={() => { setVariables(variables.filter((_, j) => j !== i)); setOpen(null) }}>Delete variable</button>
      </div>}
    </div>)}
    <button className="link" onClick={() => { setVariables([...variables, { name: `variable${variables.length + 1}`, type: 'string', default: '', description: '' }]); setOpen(variables.length) }}>+ Add variable</button>
  </div>
}

// Live view of the conversation's state, above the messages. Variables the last turn changed are
// highlighted (click one to see from → to); pinned variables stay on top while the rest scrolls.
export default function StatePanel({ values, changes, live, variables, setVariables, pins, togglePin, onCollapse, titleOf }) {
  const [editing, setEditing] = useState(false)
  const [shown, setShown] = useState(null)  // changed variable whose old value is open
  const descr = Object.fromEntries([USER_MESSAGE, ...(variables || [])].map((v) => [v.name, v.description]))
  const row = ([k, v]) => {
    const change = changes[k]
    const open = !!change && shown === k
    const flip = () => setShown(open ? null : k)
    const pinned = pins.includes(k)
    const box = k.startsWith('nodes.') ? k.slice(6) : null  // a box's output
    return <div key={k} className={`ss-row ${change ? 'hot' : ''}`} title={box ? `state.${k} · output of ${titleOf(box)}` : descr[k] || (change ? 'Changed in the last turn: click to see how' : '')}
      {...(change && { role: 'button', tabIndex: 0, 'aria-expanded': open, onClick: flip,
        onKeyDown: (e) => { if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); flip() } } })}>
      <button className={`ss-pin ${pinned ? 'on' : ''}`} onClick={(e) => { e.stopPropagation(); togglePin(k) }} title={pinned ? 'Unpin' : 'Keep on top'} aria-label={`${pinned ? 'Unpin' : 'Pin'} ${k}`} aria-pressed={pinned}>📌</button>
      <span className="ss-k">{k}</span>
      <span className="ss-v">{show(v)}</span>
      {open && <div className="ss-diff"><span>{show(change.from)}</span> → <b>{show(change.to)}</b></div>}
    </div>
  }
  const { nodes = {}, ...vars } = values
  const entries = [...Object.entries(vars), ...Object.entries(nodes).map(([id, v]) => [`nodes.${id}`, v])]
  const top = entries.filter(([k]) => pins.includes(k))
  const rest = entries.filter(([k]) => !pins.includes(k))
  return <div className="state-side">
    <div className="ss-h">
      <div><b>State</b><small>{editing ? 'variables & starting values' : live ? 'live · this conversation' : 'starting values'}</small></div>
      <div className="row">
        <button className={`x ${editing ? 'on' : ''}`} title={editing ? 'Back to live values' : 'Add or change variables'} onClick={() => setEditing(!editing)}>{editing ? '✓' : '✎'}</button>
        <button className="x" title="Hide state" onClick={onCollapse}>×</button>
      </div>
    </div>
    {!editing && top.length > 0 && <div className="ss-list ss-pinned">{top.map(row)}</div>}
    <div className="ss-scroll">
      {editing ? <VariablesEditor variables={variables} setVariables={setVariables} /> : <div className="ss-list">
        {rest.map(row)}
        {!variables.length && <div className="muted small">No variables of your own yet. Press ✎ to add one.</div>}
      </div>}
    </div>
  </div>
}
