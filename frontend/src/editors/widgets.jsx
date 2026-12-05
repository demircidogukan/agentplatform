import { useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { OPS, compileRows, kindsOf } from '../logic.js'

// Building blocks of the box editors (and a few other panels).

export const TYPES = ['string', 'number', 'integer', 'boolean', 'json']

// ── small building blocks ────────────────────────────────────────────────────

export function Field({ label, hint, children }) {
  return <label className="field">{label && <span>{label}</span>}{children}{hint && <small>{hint}</small>}</label>
}

// Pixel position of the caret inside a textarea/input (mirror-div technique), in viewport coordinates.
const MIRROR_PROPS = ['boxSizing', 'width', 'height', 'overflowX', 'overflowY', 'borderTopWidth', 'borderRightWidth', 'borderBottomWidth',
  'borderLeftWidth', 'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft', 'fontStyle', 'fontVariant', 'fontWeight', 'fontStretch',
  'fontSize', 'lineHeight', 'fontFamily', 'textAlign', 'textTransform', 'textIndent', 'letterSpacing', 'wordSpacing', 'tabSize']
function caretCoords(el, pos) {
  const cs = getComputedStyle(el)
  const div = document.createElement('div')
  const isInput = el.tagName === 'INPUT'
  for (const k of MIRROR_PROPS) div.style[k] = cs[k]
  Object.assign(div.style, { position: 'absolute', visibility: 'hidden', top: '0', left: '-9999px',
    whiteSpace: isInput ? 'pre' : 'pre-wrap', wordWrap: isInput ? 'normal' : 'break-word' })
  div.textContent = el.value.slice(0, pos)
  const mark = document.createElement('span')
  mark.textContent = el.value.slice(pos) || '.'
  div.appendChild(mark)
  document.body.appendChild(div)
  const r = el.getBoundingClientRect()
  const lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.4
  const out = { left: r.left + mark.offsetLeft - el.scrollLeft, top: r.top + mark.offsetTop - el.scrollTop + lh }
  document.body.removeChild(div)
  out.left = Math.min(Math.max(out.left, r.left), r.right - 40)
  out.top = Math.min(Math.max(out.top, r.top + lh), r.bottom + 2)
  return out
}

// `{{` typed right before the caret, optionally followed by a partial name: "{{ sta", "{{state.na"
const TRIGGER = /\{\{\s*([\w.]*)$/
const tokenOf = (code) => code.replace(/^\{\{\s*/, '').replace(/\s*\}\}$/, '')

// A text box where typing {{ opens a picker of variables (and tool inputs, last message…) at the cursor.
export function JText({ value, onChange, rows = 3, variables = [], extra = [], placeholder, single, mono, hint = true }) {
  const ref = useRef(null)
  const [menu, setMenu] = useState(null) // { start, end, query, left, top }
  const [hi, setHi] = useState(0)
  const lastQuery = useRef(null)
  const items = [
    ...variables.map((v) => ({ token: `state.${v.name}`, label: v.label || v.name, kind: 'state', hint: v.label ? `state.${v.name}` : v.description || v.type || 'variable' })),
    ...extra.map((x) => ({ token: tokenOf(x.code), label: x.label, kind: x.cls === 'arg' ? 'arg' : 'sys', hint: tokenOf(x.code) })),
  ]
  const q = (menu?.query || '').toLowerCase().replace(/^(state|args)\.?/, '')
  const shown = menu ? items.filter((it) => !q || it.label.toLowerCase().includes(q) || it.token.toLowerCase().includes(q))
    .sort((a, b) => (b.label.toLowerCase().startsWith(q) ? 1 : 0) - (a.label.toLowerCase().startsWith(q) ? 1 : 0)) : []

  const check = () => {
    const el = ref.current
    if (!el || !items.length || el.selectionStart !== el.selectionEnd) return setMenu(null)
    const at = el.selectionStart
    const m = TRIGGER.exec(el.value.slice(0, at))
    if (!m) { lastQuery.current = null; return setMenu(null) }
    if (lastQuery.current !== m[1]) { lastQuery.current = m[1]; setHi(0) }
    setMenu({ start: at - m[0].length, end: at, query: m[1], ...caretCoords(el, at) })
  }
  const pick = (it) => {
    const el = ref.current
    const v = value || ''
    let end = menu.end
    const tail = /^[\w.]*\s*\}\}/.exec(v.slice(end)) // replacing inside an existing {{ … }}
    if (tail) end += tail[0].length
    const token = `{{ ${it.token} }}`
    onChange(v.slice(0, menu.start) + token + v.slice(end))
    setMenu(null)
    const caret = menu.start + token.length
    requestAnimationFrame(() => { if (el) { el.focus(); el.selectionStart = el.selectionEnd = caret } })
  }
  const onKeyDown = (e) => {
    if (!menu || !shown.length) return
    if (e.key === 'ArrowDown') { e.preventDefault(); setHi((hi + 1) % shown.length) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setHi((hi - 1 + shown.length) % shown.length) }
    else if (e.key === 'Enter' || e.key === 'Tab') { e.preventDefault(); pick(shown[Math.min(hi, shown.length - 1)]) }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setMenu(null) }
  }

  const Tag = single ? 'input' : 'textarea'
  return <div className="jtext">
    <Tag ref={ref} rows={single ? undefined : rows} className={mono ? 'mono' : undefined} value={value || ''} placeholder={placeholder}
      onChange={(e) => { onChange(e.target.value); requestAnimationFrame(check) }}
      onKeyDown={onKeyDown} onKeyUp={(e) => { if (!menu || !['ArrowDown', 'ArrowUp', 'Enter', 'Tab', 'Escape'].includes(e.key)) check() }}
      onClick={check} onBlur={() => setTimeout(() => setMenu(null), 120)} onScroll={() => menu && check()} />
    {hint && items.length > 0 && <div className="jtext-hint">Type <code>{'{{'}</code> to insert a variable</div>}
    {menu && shown.length > 0 && createPortal(
      <div className="var-menu" style={{ left: menu.left, top: menu.top }} onMouseDown={(e) => e.preventDefault()}>
        {shown.map((it, i) => <div key={it.token} className={`vm-item ${i === hi ? 'on' : ''}`} onMouseEnter={() => setHi(i)} onClick={() => pick(it)}>
          <span className={`vm-k ${it.kind}`}>{it.kind === 'state' ? 'state' : it.kind === 'arg' ? 'input' : 'sys'}</span>
          <b>{it.label}</b><span className="vm-h">{it.hint}</span>
        </div>)}
        <div className="vm-foot">↑↓ choose · Enter insert · Esc close</div>
      </div>, document.body)}
  </div>
}

export const SYS = [
  { label: 'today', code: '{{ today }}' },
]

// What a model is for. Chosen when it is added in ⚙ Models.
export const KINDS = [
  { id: 'chat', title: 'LLM', badge: 'LLM', model: 'anthropic/claude-haiku-5.5',
    help: 'Any language model: conversation, decisions and background writing (progress messages, summaries, examples).' },
  { id: 'decision', title: 'Decision model', badge: 'decision', model: '~typesafe/jev-latest',
    help: 'Decides: which instructions apply, reply checks, AI routing, test grading. An LLM or a decision model such as Jev.' },
  { id: 'embedding', title: 'Embedding model', badge: 'embedding', model: 'openai/text-embedding-3-small',
    help: 'Powers search: knowledge bases, matching instructions and glossary terms.' },
]
export const kindOf = (m) => KINDS.find((k) => k.id === (m.kind || 'chat')) || KINDS[0]
// Jev-style models answer yes/no questions only (mirrors ModelProfile.decisions_api).
export const isDecisionsApi = (m) => m.kind === 'decision' && (m.provider || 'openrouter') === 'openrouter' && /typesafe\/|jev/i.test(m.model || '')

// Picks from the shared model list (⚙ Models). `kind` is the use the slot is for; general
// LLMs may also fill decision slots unless `llms` is false. `decisionsApi` = the slot can
// run a Jev-style model. `empty` is the label of "no choice".
export function ModelSelect({ value, onChange, models, kind = 'chat', empty = '— pick a model —', decisionsApi = false, llms = true }) {
  const fits = (k) => models.filter((m) => (m.kind || 'chat') === k && (decisionsApi || !isDecisionsApi(m)))
  const kinds = kind === 'decision' && llms ? [kind, 'chat'] : [kind]
  const groups = kinds.map((k) => [KINDS.find((x) => x.id === k), fits(k)]).filter(([, list]) => list.length)
  const selected = models.find((m) => m.id === value)
  const unusable = selected && !groups.some(([, list]) => list.includes(selected))
  // The model's name is the name; tags tell the choices apart.
  const text = (m) => [m.model, (m.tags || []).join(', ')].filter(Boolean).join(' · ')
  return <span className="model-pick">
    <select className={!value && empty.startsWith('—') ? 'missing' : ''} value={value || ''} onChange={(e) => onChange(e.target.value || null)}>
      <option value="">{empty}</option>
      {groups.map(([k, list]) => <optgroup key={k.id} label={`${k.title}s`}>
        {list.map((m) => <option key={m.id} value={m.id}>{text(m)}</option>)}
      </optgroup>)}
      {value && !selected && <option value={value}>removed model, pick another</option>}
      {unusable && <option value={value}>{selected.model} (doesn’t fit here)</option>}
    </select>
    {selected?.tags?.length > 0 && <span className="model-tags">{selected.tags.map((t) => <span key={t} className="tag hi">{t}</span>)}</span>}
  </span>
}

// Variable update rows (set / add / copy / formula). `sources` are what "copy" can read.
export function Updates({ items, onChange, variables, sources = [], formulaHint = 'state.count + 1' }) {
  return <List items={items || []} onChange={onChange} addLabel="Add update"
    make={() => ({ variable: '', action: 'set', input: '' })}
    render={(u, su) => <div className="row">
      <VarSelect value={u.variable} onChange={(variable) => su({ variable })} variables={variables} empty="variable…" />
      <select value={u.action} onChange={(e) => su({ action: e.target.value, value: e.target.value === 'formula' ? String(u.input ?? '') : '' })} style={{ width: 110, flex: 'none' }}>
        <option value="set">set to</option><option value="add">add</option>
        {sources.length > 0 && <option value="copy">copy</option>}<option value="formula">formula</option>
      </select>
      {u.action === 'copy'
        ? <select value={u.input || ''} onChange={(e) => su({ input: e.target.value })}><option value="">from…</option>
          {sources.map((x) => <option key={x.value || x} value={x.value || x}>{x.label || x}</option>)}
          {u.input && !sources.some((x) => (x.value || x) === u.input) && <option>{u.input}</option>}</select>
        : <input className={u.action === 'formula' ? 'mono' : ''} value={u.input ?? ''} placeholder={u.action === 'formula' ? formulaHint : 'value'}
          onChange={(e) => su({ input: e.target.value, value: u.action === 'formula' ? e.target.value : '' })} />}
    </div>} />
}

export function Pairs({ items, onChange, addLabel, namePh = 'name', valuePh = 'value — type {{ for a variable', variables = [], extra = [] }) {
  return <List items={items || []} onChange={onChange} addLabel={addLabel} make={() => ({ name: '', value: '' })}
    render={(h, sh) => <div className="row">
      <input className="mono" placeholder={namePh} value={h.name} onChange={(e) => sh({ name: e.target.value })} />
      <JText single mono hint={false} placeholder={valuePh} value={h.value} onChange={(value) => sh({ value })} variables={variables} extra={extra} />
    </div>} />
}

export function VarSelect({ value, onChange, variables, empty = '— none —' }) {
  return <select value={value || ''} onChange={(e) => onChange(e.target.value)}>
    <option value="">{empty}</option>
    {variables.map((v) => <option key={v.name} value={v.name}>{v.name}</option>)}
    {value && !variables.some((v) => v.name === value) && <option value={value}>{value} (not declared)</option>}
  </select>
}

export function Check({ checked, onChange, children }) {
  return <label className="check"><input type="checkbox" checked={!!checked} onChange={(e) => onChange(e.target.checked)} />{children}</label>
}

// Edits a list; `render(item, set, i)` draws one item.
export function List({ items, onChange, render, make, addLabel }) {
  const set = (i) => (patch) => onChange(items.map((x, k) => (k === i ? { ...x, ...patch } : x)))
  return <div className="list">
    {items.map((it, i) => <div className="list-row" key={i}>
      <div className="grow">{render(it, set(i), i)}</div>
      <button className="x" title="Remove" onClick={() => onChange(items.filter((_, k) => k !== i))}>×</button>
    </div>)}
    <button className="link" onClick={() => onChange([...items, make()])}>+ {addLabel}</button>
  </div>
}

// Condition rows ↔ a Jinja boolean. data: {conditions, match, [key]: compiled, raw}.
export function Conditions({ data, onChange, fields, exprKey = 'expression', emptyText = 'Always true' }) {
  const kinds = kindsOf(fields)
  const rows = data.conditions || []
  const match = data.match || 'all'
  const commit = (patch) => {
    const next = { conditions: rows, match, ...patch }
    onChange({ ...patch, [exprKey]: compileRows(next.conditions, next.match, kinds) })
  }
  if (data.raw) {
    return <div>
      <textarea className="mono" rows={3} value={data[exprKey] || ''} placeholder="state.card_status == 'blocked'"
        onChange={(e) => onChange({ [exprKey]: e.target.value })} />
      <button className="link subtle" onClick={() => onChange({ raw: false, conditions: [], [exprKey]: '' })}>Use simple rows instead</button>
    </div>
  }
  const fieldGroups = [...new Set(fields.map((f) => f.group))]
  return <div>
    {rows.length > 1 && <div className="small muted">True when <select className="inline" value={match} onChange={(e) => commit({ match: e.target.value })}>
      <option value="all">all</option><option value="any">any</option></select> of these hold:</div>}
    <div className="conds">
      {rows.map((r, i) => {
        const set = (patch) => commit({ conditions: rows.map((x, k) => (k === i ? { ...x, ...patch } : x)) })
        const op = OPS[r.op] || {}
        return <div className="cond" key={i}>
          <select value={r.left || ''} onChange={(e) => set({ left: e.target.value })}>
            <option value="">field…</option>
            {fieldGroups.map((g) => <optgroup key={g} label={g}>
              {fields.filter((f) => f.group === g).map((f) => <option key={f.key} value={f.key}>{f.label}</option>)}
            </optgroup>)}
          </select>
          <select value={r.op || 'eq'} onChange={(e) => set({ op: e.target.value })}>
            {Object.entries(OPS).map(([k, o]) => <option key={k} value={k}>{o.label}</option>)}
          </select>
          {op.unary ? <span /> : <input value={r.value ?? ''} placeholder={r.op === 'in' ? 'a, b, c' : 'value'} onChange={(e) => set({ value: e.target.value })} />}
          <button className="x" onClick={() => commit({ conditions: rows.filter((_, k) => k !== i) })}>×</button>
        </div>
      })}
    </div>
    {!rows.length && <div className="tiny">{emptyText}</div>}
    <div className="row between">
      <button className="link" onClick={() => commit({ conditions: [...rows, { left: fields[0]?.key || '', op: 'eq', value: '' }] })}>+ Add check</button>
      <button className="link subtle" onClick={() => onChange({ raw: true })}>Write the expression</button>
    </div>
    {data[exprKey] && <details className="jinja"><summary>Jinja</summary><code>{data[exprKey]}</code></details>}
  </div>
}

// Similarity mode, the same in the router, a Condition box and a prompt part.
export function Examples({ value, onChange }) {
  const items = value || []
  return <div>
    {items.map((text, i) => <div className="row" key={i}>
      <input className="grow" autoFocus={!text} value={text} placeholder="Example message, e.g. I lost my card"
        onChange={(e) => onChange(items.map((x, k) => (k === i ? e.target.value : x)))} />
      <button className="x" title="Remove example" onClick={() => onChange(items.filter((_, k) => k !== i))}>×</button>
    </div>)}
    <button className="link" onClick={() => onChange([...items, ''])}>+ Add example</button>
  </div>
}

export function Threshold({ value, onChange }) {
  return <Field label="Threshold" hint="0 to 1. Higher = the message must be closer to an example. The right value depends on the embedding model.">
    <input type="number" min={0} max={1} step={0.05} value={value ?? 0.5}
      onChange={(e) => onChange(Math.min(1, Math.max(0, Number(e.target.value) || 0)))} />
  </Field>
}
