import { useEffect, useRef, useState } from 'react'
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
    help: 'Decides: which instructions apply, AI routing, test grading. An LLM or a decision model such as Jev.' },
  { id: 'embedding', title: 'Embedding model', badge: 'embedding', model: 'openai/text-embedding-3-small',
    help: 'Powers search: knowledge bases and Similarity checks.' },
]
export const kindOf = (m) => KINDS.find((k) => k.id === (m.kind || 'chat')) || KINDS[0]
// Jev-style models answer yes/no questions only (mirrors ModelProfile.decisions_api).
export const isDecisionsApi = (m) => m.kind === 'decision' && (m.provider || 'openrouter') === 'openrouter' && /typesafe\/|jev/i.test(m.model || '')

// A model's tags, in gold so they don't read as part of its name.
const ModelTags = ({ tags }) => tags?.length > 0 && <span className="model-tags">{tags.map((t) => <span key={t} className="tag gold">{t}</span>)}</span>

// A drop-down of models. Not a <select>: its options are plain text, so tags couldn't be styled.
function ModelDropdown({ value, onChange, groups, missing }) {
  const ref = useRef(null)
  const list = useRef(null)
  const [pos, setPos] = useState(null) // where the open list sits; null = closed
  const [hi, setHi] = useState(0)
  const options = groups.flatMap((g) => g.options)
  const current = options.find((o) => o.value === value) || options[0]

  const open = () => {
    const r = ref.current.getBoundingClientRect()
    const width = Math.max(r.width, 320)
    const below = window.innerHeight - r.bottom - 12
    const up = below < 240 && r.top > below
    setHi(Math.max(0, options.indexOf(current)))
    setPos({ width, left: Math.max(8, Math.min(r.left, window.innerWidth - width - 8)), maxHeight: Math.min(360, up ? r.top - 12 : below),
      ...(up ? { bottom: window.innerHeight - r.top + 4 } : { top: r.bottom + 4 }) })
  }
  const close = () => setPos(null)
  const pick = (o) => { close(); ref.current.focus(); if (o.value !== value) onChange(o.value || null) }

  // The list is fixed on screen: close it on a click elsewhere or when the page moves under it.
  useEffect(() => {
    if (!pos) return
    const away = (e) => { if (!ref.current.contains(e.target) && !list.current?.contains(e.target)) close() }
    const events = [['mousedown', away], ['scroll', away], ['resize', close]]
    events.forEach(([n, f]) => window.addEventListener(n, f, true))
    return () => events.forEach(([n, f]) => window.removeEventListener(n, f, true))
  }, [pos])
  useEffect(() => { if (pos) list.current?.querySelector('.mm-item.on')?.scrollIntoView({ block: 'nearest' }) }, [pos, hi])

  const onKeyDown = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key]
    if (!pos) { if (step) { e.preventDefault(); open() } return }
    if (step) { e.preventDefault(); setHi((hi + step + options.length) % options.length) }
    else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(options[hi]) }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close() }
    else if (e.key === 'Tab') close()
  }

  return <>
    {/* nokey: Delete / Backspace here must not delete the selected box */}
    <button ref={ref} type="button" className={`model-btn nokey ${missing ? 'missing' : ''}`} aria-haspopup="listbox" aria-expanded={!!pos}
      title={current.label} onClick={() => (pos ? close() : open())} onKeyDown={onKeyDown}>
      <span>{current.label}</span>
    </button>
    {pos && createPortal(
      <div ref={list} className="model-menu" role="listbox" style={pos} onMouseDown={(e) => e.preventDefault()} onClick={(e) => { e.preventDefault(); e.stopPropagation() }}>
        {groups.map((g) => <div key={g.title || g.options[0].value} role="group">
          {g.title && <div className="mm-group">{g.title}</div>}
          {g.options.map((o) => <div key={o.value} role="option" aria-selected={o === current}
            className={`mm-item ${options[hi] === o ? 'on' : ''} ${o === current ? 'sel' : ''}`}
            onMouseEnter={() => setHi(options.indexOf(o))} onClick={() => pick(o)}>
            <span className="mm-name">{o.label}</span><ModelTags tags={o.tags} />
          </div>)}
        </div>)}
      </div>, document.body)}
  </>
}

// Picks from the shared model list (⚙ Models). `kind` is the use the slot is for; general
// LLMs may also fill decision slots unless `llms` is false. `decisionsApi` = the slot can
// run a Jev-style model. `empty` is the label of "no choice".
export function ModelSelect({ value, onChange, models, kind = 'chat', empty = '— pick a model —', decisionsApi = false, llms = true }) {
  const fits = (k) => models.filter((m) => (m.kind || 'chat') === k && (decisionsApi || !isDecisionsApi(m)))
  const kinds = kind === 'decision' && llms ? [kind, 'chat'] : [kind]
  const found = kinds.map((k) => [KINDS.find((x) => x.id === k), fits(k)]).filter(([, list]) => list.length)
  const selected = models.find((m) => m.id === value)
  const unusable = selected && !found.some(([, list]) => list.includes(selected))
  const other = []
  if (value && !selected) other.push({ value, label: 'removed model, pick another' })
  if (unusable) other.push({ value, label: `${selected.model} (doesn’t fit here)` })
  const groups = [
    { options: [{ value: '', label: empty }] },
    ...found.map(([k, list]) => ({ title: `${k.title}s`, options: list.map((m) => ({ value: m.id, label: m.model, tags: m.tags })) })),
    ...(other.length ? [{ options: other }] : []),
  ]
  return <span className="model-pick">
    <ModelDropdown value={value || ''} onChange={onChange} groups={groups} missing={!value && empty.startsWith('—')} />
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

// How long a section stays open after one of its triggers held (instruction data keep_open / keep_turns).
export function KeepOpen({ data, onChange }) {
  const keep = data.keep_open || 'turn'
  return <div className="row">
    <Field label="Stays open after a trigger">
      <select value={keep} onChange={(e) => onChange({ keep_open: e.target.value })}>
        <option value="turn">For that message only</option>
        <option value="turns">For some more messages</option>
        <option value="conversation">For the rest of the conversation</option>
      </select>
    </Field>
    {keep === 'turns' && <Field label="More messages"><input type="number" min={1} value={data.keep_turns ?? 3} onChange={(e) => onChange({ keep_turns: Math.max(1, Math.round(Number(e.target.value)) || 1) })} /></Field>}
  </div>
}

// Words of a "mention" condition, typed with commas between them.
export function Words({ value, onChange }) {
  const [text, setText] = useState((value || []).join(', '))
  return <input value={text} placeholder="FAST, instant transfer" onChange={(e) => {
    setText(e.target.value)
    onChange(e.target.value.split(',').map((s) => s.trim()).filter(Boolean))
  }} />
}
