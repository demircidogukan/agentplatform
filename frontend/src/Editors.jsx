import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { api } from './api.js'
import { ALL_DEFS, FLOW_DEFS, TOOL_KINDS } from './nodes.jsx'
import { OPS, compileRows, fieldCatalog, kindsOf, outputName, slug, uid } from './logic.js'

const TYPES = ['string', 'number', 'integer', 'boolean', 'json']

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

const SYS = [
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
function Updates({ items, onChange, variables, sources = [], formulaHint = 'state.count + 1' }) {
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

function Pairs({ items, onChange, addLabel, namePh = 'name', valuePh = 'value — type {{ for a variable', variables = [], extra = [] }) {
  return <List items={items || []} onChange={onChange} addLabel={addLabel} make={() => ({ name: '', value: '' })}
    render={(h, sh) => <div className="row">
      <input className="mono" placeholder={namePh} value={h.name} onChange={(e) => sh({ name: e.target.value })} />
      <JText single mono hint={false} placeholder={valuePh} value={h.value} onChange={(value) => sh({ value })} variables={variables} extra={extra} />
    </div>} />
}

function VarSelect({ value, onChange, variables, empty = '— none —' }) {
  return <select value={value || ''} onChange={(e) => onChange(e.target.value)}>
    <option value="">{empty}</option>
    {variables.map((v) => <option key={v.name} value={v.name}>{v.name}</option>)}
    {value && !variables.some((v) => v.name === value) && <option value={value}>{value} (not declared)</option>}
  </select>
}

function Check({ checked, onChange, children }) {
  return <label className="check"><input type="checkbox" checked={!!checked} onChange={(e) => onChange(e.target.checked)} />{children}</label>
}

// Edits a list; `render(item, set, i)` draws one item.
function List({ items, onChange, render, make, addLabel }) {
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

// ── flow box editors ─────────────────────────────────────────────────────────

function StateEditor({ d, set }) {
  const vars = d.variables || []
  return <>
    <div className="hint-box">Variables live for the whole conversation. Set variables boxes and tools change them; every box can read them. A test chat can override their starting values.</div>
    <div className="section-h">Variables</div>
    <List items={vars} onChange={(variables) => set({ variables })} addLabel="Add variable"
      make={() => ({ name: '', type: 'string', default: '', description: '' })}
      render={(v, sv) => <div className="var-edit">
        <div className="row">
          <input className="mono" placeholder="name" value={v.name} onChange={(e) => sv({ name: slug(e.target.value, '').replace(/^(\d)/, '_$1') })} />
          <select value={v.type} onChange={(e) => sv({ type: e.target.value })} style={{ width: 100, flex: 'none' }}>{TYPES.map((t) => <option key={t}>{t}</option>)}</select>
        </div>
        <div className="row">
          <input placeholder="starting value" value={v.default ?? ''} onChange={(e) => sv({ default: e.target.value })} />
          <input placeholder="what it holds" value={v.description || ''} onChange={(e) => sv({ description: e.target.value })} />
        </div>
      </div>} />
  </>
}

// [role, title, hint, model kind, can run a Jev-style model]
const ENGINE_ROLES = [
  ['relevance', 'Decision: which instructions apply', 'Picks the instructions that fit each message', 'decision', true],
  ['checker', 'Decision: check replies and tool calls', 'Runs when an instruction or the agent asks for a check', 'decision'],
  ['progress', 'Progress messages', 'Writes the short “one moment…” message before slow tools', 'chat'],
  ['summarizer', 'History summary', 'Summarises long conversations', 'chat'],
  ['enrichment', 'Example writer', 'Writes example messages for instructions (once, cached)', 'chat'],
  ['embedding', 'Embedding: instruction and glossary search', 'Pre-filters instructions and glossary terms', 'embedding'],
]

// A checked reply is never streamed (mirrors agent_streams in compiler/build.py).
function StreamSwitch({ d, set }) {
  const checked = d.check_replies || (d.canvas?.nodes || []).some((n) => n.type === 'instruction' && n.data.check_reply)
  return <div style={{ marginBottom: 12 }}>
    <label className="check"><input type="checkbox" disabled={checked} checked={!checked && d.stream !== false} onChange={(e) => set({ stream: e.target.checked })} />Stream the reply as it is written</label>
    {checked && <div className="tiny">Off while replies are checked: the user would see drafts the check rejects.</div>}
  </div>
}

// The prompt itself (personality, instructions) is written on the agent's canvas; this holds only its settings.
function AgentEditor({ d, set, ctx, id }) {
  const engine = d.engine_models || {}
  const builtin = ctx.catalog?.builtin || {}
  const setEngine = (patch) => set({ engine_models: { ...engine, ...patch } })
  const picked = ENGINE_ROLES.filter(([k]) => engine[k]).length
  return <>
    <Field label="Agent name" hint="How the agent refers to itself."><input value={d.name || ''} onChange={(e) => set({ name: e.target.value })} /></Field>
    <Field label="Conversation model" hint="Talks with the user: writes the replies and decides tool calls.">
      <ModelSelect value={d.model} onChange={(model) => set({ model })} models={ctx.models} />
    </Field>
    <details className="more-box" open={picked > 0 || undefined}>
      <summary>Other models <small>{picked ? `${picked} chosen` : 'built-in defaults'}</small></summary>
      <div className="tiny" style={{ marginBottom: 8 }}>The instruction engine makes its own, smaller model calls. Pick one for each from ⚙ Models, or leave the built-in default.</div>
      {ENGINE_ROLES.map(([k, label, help, kind, decisionsApi]) => <Field key={k} label={label} hint={help}>
        <ModelSelect value={engine[k]} models={ctx.models} kind={kind} decisionsApi={decisionsApi} empty={`built-in: ${builtin[k] || 'default'}`}
          onChange={(v) => setEngine(k === 'relevance' ? { [k]: v, batch_relevance: null } : { [k]: v })} />
      </Field>)}
    </details>
    <div className="row">
      <Field label="Reasoning">
        <select value={d.reasoning_level || 'medium'} onChange={(e) => set({ reasoning_level: e.target.value })}>
          {['min', 'low', 'medium', 'high', 'max'].map((x) => <option key={x}>{x}</option>)}
        </select>
      </Field>
    </div>
    {ctx.interactive && <StreamSwitch d={d} set={set} />}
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
    <div className="col-checks">
      <Check checked={d.check_replies} onChange={(check_replies) => set({ check_replies })}>Check every reply against the instructions</Check>
      <Check checked={d.check_tool_calls} onChange={(check_tool_calls) => set({ check_tool_calls })}>Check tool calls before they run</Check>
    </div>
    <button className="primary wide" onClick={() => ctx.openCanvas(id)}>Open the agent canvas ↘</button>
  </>
}

function LLMEditor({ d, set, ctx }) {
  return <>
    <Field label="LLM"><ModelSelect value={d.model} onChange={(model) => set({ model })} models={ctx.models} /></Field>
    <Field label="System prompt"><JText rows={3} value={d.system} onChange={(system) => set({ system })} variables={ctx.readable} extra={SYS} /></Field>
    <Field label="Prompt"><JText rows={4} value={d.prompt} onChange={(prompt) => set({ prompt })} variables={ctx.readable} extra={SYS} placeholder="empty = what the user said" /></Field>
    <Check checked={d.include_history} onChange={(include_history) => set({ include_history })}>Send the conversation before the prompt</Check>
    <div className="section-h" style={{ marginTop: 14 }}>Output</div>
    <div className="seg">
      {[['text', 'Text'], ['json', 'JSON fields']].map(([k, l]) => <button key={k} className={d.output === k ? 'on' : ''} onClick={() => set({ output: k })}>{l}</button>)}
    </div>
    {d.output === 'json'
      ? <>
        <div className="tiny">Each field is part of this box’s output.</div>
        <List items={d.fields || []} onChange={(fields) => set({ fields })} addLabel="Add field"
          make={() => ({ name: '', type: 'string', description: '' })}
          render={(f, sf) => <div className="var-edit">
            <div className="row">
              <input className="mono" placeholder="name" value={f.name} onChange={(e) => sf({ name: slug(e.target.value, '') })} />
              <select value={f.type} onChange={(e) => sf({ type: e.target.value })} style={{ width: 100, flex: 'none' }}>{TYPES.map((t) => <option key={t}>{t}</option>)}</select>
            </div>
            <input placeholder="what to put here" value={f.description || ''} onChange={(e) => sf({ description: e.target.value })} />
            <input placeholder="allowed values (comma separated, optional)" value={(f.enum || []).join(', ')}
              onChange={(e) => sf({ enum: e.target.value ? e.target.value.split(',').map((x) => x.trim()) : null })} />
          </div>} />
      </>
      : d.send_to_chat && <div className="error-box">This box used to answer the user. Replace it with an Agent or a fixed reply, or
        <button className="link" onClick={() => set({ send_to_chat: false })}>keep it for its output only</button></div>}
  </>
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

function RouterEditor({ d, set, ctx }) {
  const fields = fieldCatalog(ctx.readable)
  const routes = d.routes || []
  const setRoute = (i, patch) => set({ routes: routes.map((r, k) => (k === i ? { ...r, ...patch } : r)) })
  return <>
    <div className="seg">
      {[['rules', 'Check variables'], ['llm', 'AI decides'], ['similarity', 'Similarity']].map(([k, l]) => <button key={k} className={d.mode === k ? 'on' : ''}
        onClick={() => set(k === 'similarity' && !d.embedding_model
          ? { mode: k, embedding_model: ctx.models.find((m) => m.kind === 'embedding')?.id || null }
          : { mode: k })}>{l}</button>)}
    </div>
    <div className="hint-box">{d.mode === 'llm'
      ? 'A model reads the conversation and picks the route whose description fits. Nothing fits → “else”.'
      : d.mode === 'similarity'
      ? 'The last user message is compared with each route’s examples. The closest route wins; below the threshold → “else”.'
      : 'Routes are checked top to bottom; the first true one wins. None true → “else”.'}</div>
    {routes.map((r, i) => <div className="case open" key={r.id}>
      <div className="case-h">
        <span className="num">{i + 1}</span>
        <input className="grow" value={r.label} placeholder="Route name" onChange={(e) => setRoute(i, { label: e.target.value })} />
        <button className="x" disabled={i === 0} title="Move up" onClick={() => { const rs = [...routes];[rs[i - 1], rs[i]] = [rs[i], rs[i - 1]]; set({ routes: rs }) }}>↑</button>
        <button className="x" title="Remove route" onClick={() => set({ routes: routes.filter((_, k) => k !== i) })}>×</button>
      </div>
      <div className="case-b">
        {d.mode === 'llm'
          ? <textarea rows={2} placeholder="When to choose it, e.g. lost or stolen cards, card limits" value={r.description || ''} onChange={(e) => setRoute(i, { description: e.target.value })} />
          : d.mode === 'similarity'
          ? <Examples value={r.examples} onChange={(examples) => setRoute(i, { examples })} />
          : <Conditions data={r} onChange={(patch) => setRoute(i, patch)} fields={fields} emptyText="No checks: always true" />}
      </div>
    </div>)}
    <button className="link" onClick={() => {
      const n = routes.length + 1
      set({ routes: [...routes, { id: uid('route'), label: `Route ${n}`, expression: '', description: '', conditions: [], match: 'all' }] })
    }}>+ Add route</button>
    {d.mode === 'llm' && <>
      <Field label="Decision model"><ModelSelect value={d.model} onChange={(model) => set({ model })} models={ctx.models} kind="decision" decisionsApi llms={false} /></Field>
      <Field label="Messages to look at" hint="The most recent user and agent messages the model reads. 1 = only the last one.">
        <input type="number" min={1} step={1} value={d.history ?? 20}
          onChange={(e) => set({ history: Math.max(1, Math.round(Number(e.target.value)) || 1) })} />
      </Field>
    </>}
    {d.mode === 'similarity' && <>
      <Field label="Embedding model"><ModelSelect value={d.embedding_model} onChange={(embedding_model) => set({ embedding_model })} models={ctx.models} kind="embedding" /></Field>
      <Threshold value={d.threshold} onChange={(threshold) => set({ threshold })} />
    </>}
  </>
}

function SetStateEditor({ d, set, ctx }) {
  const sources = ctx.readable.map((v) => ({ value: `state.${v.name}`, label: v.label || v.name }))
  return <>
    <div className="hint-box">Runs in order, no AI. “copy” takes a box’s output or a variable. A formula is a Jinja expression: <code>state.x</code>, <code>today</code>.</div>
    <Updates items={d.updates} onChange={(updates) => set({ updates })} variables={ctx.variables} sources={sources} formulaHint="state.visits + 1" />
  </>
}

function RepliesEditor({ d, set, ctx }) {
  const rows = d.replies || []
  const setRow = (i, patch) => set({ replies: rows.map((r, k) => (k === i ? { ...r, ...patch } : r)) })
  return <>
    <div className="hint-box">Each reply has its own dot on the box. The text is sent word for word and the turn ends.</div>
    {rows.map((r, i) => <div className="case open" key={r.id}>
      <div className="case-h">
        <span className="num">{i + 1}</span>
        <input className="grow" value={r.label || ''} placeholder="Name" onChange={(e) => setRow(i, { label: e.target.value })} />
        <button className="x" title="Remove reply" onClick={() => set({ replies: rows.filter((_, k) => k !== i) })}>×</button>
      </div>
      <div className="case-b">
        <JText rows={3} value={r.text} onChange={(text) => setRow(i, { text })} variables={ctx.readable} extra={SYS} />
      </div>
    </div>)}
    <button className="link" onClick={() => set({ replies: [...rows, { id: uid('reply'), label: `Reply ${rows.length + 1}`, text: '' }] })}>+ Add reply</button>
  </>
}

function HumanInputEditor({ d, set, ctx }) {
  return <>
    <Field label="Question" hint="Sent before waiting. Empty = wait silently.">
      <JText rows={3} value={d.prompt} onChange={(prompt) => set({ prompt })} variables={ctx.readable} />
    </Field>
    <div className="tiny" style={{ marginTop: 8 }}>The next user message is the answer, and the flow continues from this box instead of from State.</div>
  </>
}

// ── agent canvas editors ─────────────────────────────────────────────────────

const lines = (a) => (a || []).join('\n')
const unlines = (s) => s.split('\n')

function InstructionEditor({ d, set, ctx }) {
  return <>
    <Field label="When" hint="The situation in plain words. Empty = always applies.">
      <JText rows={2} value={d.when} onChange={(when) => set({ when })} placeholder="the user says a card was lost or stolen" variables={ctx.readable} />
    </Field>
    <Field label="Then" hint="What the agent should do. Step by step is fine.">
      <JText rows={5} value={d.then} onChange={(then) => set({ then })} variables={ctx.readable} />
    </Field>
    <div className="row">
      <Field label="Importance">
        <select value={d.importance || 'normal'} onChange={(e) => set({ importance: e.target.value })}>
          <option value="low">Low — always in the prompt, never checked</option>
          <option value="normal">Normal</option>
          <option value="high">High — checked carefully</option>
        </select>
      </Field>
      <Field label="Priority" hint="Higher wins a tie."><input type="number" value={d.priority ?? 0} onChange={(e) => set({ priority: Number(e.target.value) || 0 })} /></Field>
    </div>
    <div className="col-checks">
      <Check checked={d.check_reply} onChange={(check_reply) => set({ check_reply })}>Check the reply follows it</Check>
      <Check checked={d.check_tool_calls} onChange={(check_tool_calls) => set({ check_tool_calls })}>Check its tool calls before they run</Check>
    </div>
    <details className="more-box">
      <summary>Example messages <small>help the quick pre-filter</small></summary>
      <Field label="Messages where it applies" hint="One per line. Generated automatically if empty.">
        <textarea rows={3} value={lines(d.trigger_examples)} onChange={(e) => set({ trigger_examples: unlines(e.target.value) })} />
      </Field>
      <Field label="Messages where it does not apply">
        <textarea rows={3} value={lines(d.non_trigger_examples)} onChange={(e) => set({ non_trigger_examples: unlines(e.target.value) })} />
      </Field>
    </details>
  </>
}

function ConditionEditor({ d, set, ctx }) {
  return <>
    <div className="seg">
      {[['expression', 'Check variables'], ['ai', 'AI decides'], ['similarity', 'Similarity']].map(([k, l]) => <button key={k} className={d.mode === k ? 'on' : ''} onClick={() => set({ mode: k })}>{l}</button>)}
    </div>
    {d.mode === 'ai'
      ? <Field label="The situation" hint="Checked by the AI each turn, e.g. “the user is upset”.">
        <textarea rows={3} value={d.condition || ''} onChange={(e) => set({ condition: e.target.value })} />
      </Field>
      : d.mode === 'similarity'
      ? <>
        <div className="hint-box">True when the last user message is close to one of the examples. Uses the agent’s embedding model.</div>
        <Examples value={d.examples} onChange={(examples) => set({ examples })} />
        <Threshold value={d.threshold} onChange={(threshold) => set({ threshold })} />
      </>
      : <>
        <div className="hint-box">Checked in code every turn and again after a tool changes a variable. No AI cost.</div>
        <Conditions data={d} onChange={set} fields={fieldCatalog(ctx.readable)} />
      </>}
    <div className="tiny">Connect it above instructions: they apply only while it holds.</div>
  </>
}

function ToolEditor({ d, set, ctx, id }) {
  const kind = d.kind || 'mock'
  const params = d.parameters || []
  const argChips = params.filter((p) => p.name).map((p) => ({ label: p.name, code: `{{ args.${p.name} }}`, cls: 'arg' }))
  if (kind === 'knowledge') return <KnowledgeToolEditor d={d} set={set} ctx={ctx} id={id} />
  return <>
    <div className="seg" style={{ marginBottom: 12, flexWrap: 'wrap', maxWidth: '100%' }}>
      {Object.entries(TOOL_KINDS).filter(([k]) => k !== 'knowledge').map(([k, l]) => <button key={k} className={kind === k ? 'on' : ''} onClick={() => set({ kind: k })}>{l}</button>)}
    </div>
    {kind === 'mcp' && <McpServerSection d={d} set={set} />}
    {kind === 'mcp' && <div className="step"><span>2</span>How the agent sees it</div>}
    <div className="row">
      <Field label="Tool name" hint="What the model calls."><input className="mono" value={d.name} onChange={(e) => set({ name: slug(e.target.value, '') })} /></Field>
      <Field label="Display title"><input value={d.title || ''} onChange={(e) => set({ title: e.target.value })} /></Field>
    </div>
    <Field label="What it does" hint="The model decides when to call it from this.">
      <textarea rows={2} value={d.description || ''} onChange={(e) => set({ description: e.target.value })} />
    </Field>
    <Check checked={d.consequential} onChange={(consequential) => set({ consequential })}>Has real effects: confirm with the user first</Check>

    <div className="step"><span>{kind === 'mcp' ? 3 : 1}</span>Inputs {kind === 'mcp' && <small className="muted">— from the MCP tool</small>}</div>
    <List items={params} onChange={(parameters) => set({ parameters })} addLabel="Add input"
      make={() => ({ name: '', type: 'string', description: '', required: true })}
      render={(p, sp) => <div className="var-edit">
        <div className="row">
          <input className="mono" placeholder="name" value={p.name} onChange={(e) => sp({ name: slug(e.target.value, '') })} />
          <select value={p.type} onChange={(e) => sp({ type: e.target.value })} style={{ width: 96, flex: 'none' }}>{TYPES.map((t) => <option key={t}>{t}</option>)}</select>
          <Check checked={p.required !== false} onChange={(required) => sp({ required })}>req.</Check>
        </div>
        <input placeholder="description for the model" value={p.description || ''} onChange={(e) => sp({ description: e.target.value })} />
      </div>} />

    {kind === 'mock' && <MockCases d={d} set={set} ctx={ctx} params={params} argChips={argChips} />}
    {kind === 'http' && <HttpSection d={d} set={set} ctx={ctx} argChips={argChips} />}
    {kind === 'python' && <PythonSection d={d} set={set} ctx={ctx} params={params} />}
    {kind !== 'mock' && <AfterCall d={d} set={set} ctx={ctx} step={kind === 'mcp' ? 4 : 3} inputs={params.filter((p) => p.name).map((p) => p.name)} />}
    <Offered d={d} set={set} ctx={ctx} id={id} />
  </>
}

// When the model is offered the tool: Always, a check of its own (the same modes as a
// Condition box), or In sections: while one of the sections connected to it is in the
// prompt (the section's own conditions apply then). The agent always has every tool; a
// closed one is left out of the model call. Connections are canvas edges; an "always"
// tool with connections is treated as "section" (older projects).
function Offered({ d, set, ctx, id }) {
  const g = d.gate || { mode: 'always' }
  const links = sectionLinks(ctx, id)
  const mode = (g.mode || 'always') === 'always' && links?.kept.length ? 'section' : (g.mode || 'always')
  const setGate = (patch) => set({ gate: { ...g, ...patch } })
  const pick = (k) => {
    if (k !== 'section' && links?.kept.length) {  // a check of its own replaces the sections
      if (!confirm('This removes the tool from its sections (' + links.kept.map(sectionName).join(', ') + '). Continue?')) return
      links.kept.forEach((s) => links.unlink(s.id))
    }
    setGate({ mode: k })
  }
  const settings = mode === 'section'
    ? <SectionPicker links={{ ...links, unlink: (s) => { if ((g.mode || 'always') === 'always') setGate({ mode: 'section' }); links.unlink(s) } }} />
    : mode === 'ai'
    ? <Field label="Offered while" hint="Checked by the AI once per turn, e.g. “the user asks for a refund”.">
      <textarea rows={2} value={g.condition || ''} onChange={(e) => setGate({ condition: e.target.value })} />
    </Field>
    : mode === 'similarity'
    ? <>
      <Examples value={g.examples} onChange={(examples) => setGate({ examples })} />
      <Threshold value={g.threshold} onChange={(threshold) => setGate({ threshold })} />
    </>
    : mode === 'expression'
    ? <Conditions data={g} onChange={setGate} fields={fieldCatalog(ctx.readable)} emptyText="Always offered" />
    : null
  return <>
    <div className="step"><span>⚡</span>Offered to the model</div>
    <div className="opt-list">
      {OFFER_MODES.filter(([k]) => k !== 'section' || links).map(([k, label, desc]) => <div key={k} className={`opt ${mode === k ? 'on' : ''}`}>
        <button className="opt-head" onClick={() => mode !== k && pick(k)}>
          <span className="opt-dot" />
          <span className="opt-text"><b>{label}</b><small>{desc}</small></span>
        </button>
        {mode === k && settings && <div className="opt-body">{settings}</div>}
      </div>)}
    </div>
    {mode !== 'always' && <div className="tiny">While closed the model doesn’t see it, and a call to it is refused.</div>}
  </>
}

const OFFER_MODES = [
  ['always', 'Always', 'Offered at every step.'],
  ['section', 'In sections', 'While one of the chosen sections is in the prompt; their conditions decide.'],
  ['expression', 'Check variables', 'A rule over the variables, checked in code before every model call. No AI cost.'],
  ['ai', 'AI decides', 'The AI checks a condition once per turn.'],
  ['similarity', 'Similarity', 'The last user message is close to one of the examples (embedding model).'],
]

const sectionName = (n) => n?.data?.title || n?.data?.name || n?.data?.when || 'untitled'

// The sections (instructions, Condition boxes) connected to the tool box `id`, and how to change
// them. null outside an agent canvas.
function sectionLinks(ctx, id) {
  const c = ctx.canvas
  if (!c || !ctx.editCanvas || !id) return null
  const byId = Object.fromEntries(c.nodes.map((n) => [n.id, n]))
  const isRule = (n) => ['instruction', 'condition'].includes(n?.type)
  const kept = c.edges.filter((e) => (e.target === id && isRule(byId[e.source])) || (e.source === id && isRule(byId[e.target])))
    .map((e) => byId[e.source === id ? e.target : e.source])
  return {
    kept,
    free: c.nodes.filter((n) => n.type === 'instruction' && !kept.includes(n)),
    link: (s) => ctx.editCanvas((cv) => ({ ...cv, edges: [...cv.edges, { id: uid('e'), source: s, target: id }] })),
    unlink: (s) => ctx.editCanvas((cv) => ({ ...cv, edges: cv.edges.filter((e) => !((e.source === s && e.target === id) || (e.source === id && e.target === s))) })),
  }
}

function SectionPicker({ links }) {
  return <Field label="Sections">
    <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
      {links.kept.map((s) => <span key={s.id} className="tag">{sectionName(s)} <button className="x" title="Remove" onClick={() => links.unlink(s.id)}>×</button></span>)}
      {!links.kept.length && <span className="warn small">Pick at least one section</span>}
      {links.free.length > 0 && <select value="" onChange={(e) => e.target.value && links.link(e.target.value)} style={{ width: 'auto', flex: 'none' }}>
        <option value="">+ add section…</option>
        {links.free.map((s) => <option key={s.id} value={s.id}>{sectionName(s)}</option>)}
      </select>}
    </div>
  </Field>
}

function AfterCall({ d, set, ctx, step, inputs }) {
  return <>
    <div className="step"><span>{step}</span>After the call</div>
    <Field label="What the model sees" hint="Jinja over {{ result }} (the response). Empty = the whole result.">
      <JText rows={2} value={d.output} onChange={(output) => set({ output })} variables={ctx.readable}
        extra={[{ label: 'result', code: '{{ result | tojson }}', cls: 'arg' }]} placeholder="{{ result.status }}" />
    </Field>
    <Field label="Then update variables" hint="“copy” reads result.field; a formula can use result.x, args.x and state.x.">
      <Updates items={d.set_state} onChange={(set_state) => set({ set_state })} variables={ctx.variables}
        sources={['result', ...inputs]} formulaHint="result.balance * 1" />
    </Field>
  </>
}

function MockCases({ d, set, ctx, params, argChips }) {
  const [open, setOpen] = useState(0)
  const cases = d.cases || []
  const fields = fieldCatalog(ctx.readable, params)
  const setCase = (i, patch) => set({ cases: cases.map((c, k) => (k === i ? { ...c, ...patch } : c)) })
  return <>
    <div className="step"><span>2</span>Responses <small className="muted">— first matching one is returned</small></div>
    {cases.map((c, i) => <div key={i} className={`case ${open === i ? 'open' : ''}`}>
      <div className="case-h" onClick={() => setOpen(open === i ? -1 : i)}>
        <span className="num">{i + 1}</span>
        <div className="grow"><b>{c.label || `Response ${i + 1}`}</b><div className="small muted">{c.when ? `when ${c.when}` : 'always'}</div></div>
        <button className="x" title="Remove" onClick={(e) => { e.stopPropagation(); set({ cases: cases.filter((_, k) => k !== i) }) }}>×</button>
      </div>
      {open === i && <div className="case-b">
        <Field label="Name"><input value={c.label || ''} onChange={(e) => setCase(i, { label: e.target.value })} /></Field>
        <Field label="Returned when"><Conditions data={c} exprKey="when" onChange={(patch) => setCase(i, patch)} fields={fields} emptyText="Always (no checks)" /></Field>
        <Field label="Output" hint="Jinja: {{ args.x }} is an input, {{ state.x }} a variable.">
          <JText rows={4} value={c.output} onChange={(output) => setCase(i, { output })} variables={ctx.readable} extra={argChips} />
        </Field>
        <Field label="Then update variables">
          <Updates items={c.set_state} onChange={(set_state) => setCase(i, { set_state })} variables={ctx.variables}
            sources={params.filter((p) => p.name).map((p) => p.name)} />
        </Field>
      </div>}
    </div>)}
    <button className="link" onClick={() => { set({ cases: [...cases, { label: `Response ${cases.length + 1}`, conditions: [], match: 'all', when: '', set_state: [], output: '{"ok": true}' }] }); setOpen(cases.length) }}>+ Add response</button>
  </>
}

function HttpSection({ d, set, ctx, argChips }) {
  const h = d.http || {}
  const setH = (patch) => set({ http: { ...h, ...patch } })
  return <>
    <div className="step"><span>2</span>Request <small className="muted">— Jinja over args and state</small></div>
    <div className="row">
      <select value={h.method || 'POST'} onChange={(e) => setH({ method: e.target.value })} style={{ width: 96, flex: 'none' }}>
        {['GET', 'POST', 'PUT', 'PATCH', 'DELETE'].map((m) => <option key={m}>{m}</option>)}
      </select>
      <JText single mono value={h.url} placeholder="https://api.example.com/cards/{{ args.card_id }}" onChange={(url) => setH({ url })} variables={ctx.readable}
        extra={argChips.map((c) => ({ ...c, code: `{{ args.${c.label} }}` }))} />
    </div>
    <Field label="Headers"><Pairs items={h.headers} onChange={(headers) => setH({ headers })} addLabel="Add header" namePh="Authorization" valuePh="Bearer …" variables={ctx.readable} extra={argChips} /></Field>
    <Field label="Query parameters"><Pairs items={h.query} onChange={(query) => setH({ query })} addLabel="Add parameter" variables={ctx.readable} extra={argChips} /></Field>
    {h.method !== 'GET' && <Field label="Body" hint="Sent as JSON when it is valid JSON, otherwise as text.">
      <JText rows={4} value={h.body} onChange={(body) => setH({ body })} variables={ctx.readable}
        extra={[{ label: 'all inputs', code: '{{ args | tojson }}', cls: 'arg' }, ...argChips.map((c) => ({ ...c, code: `{{ args.${c.label} | tojson }}` }))]} />
    </Field>}
    <Field label="Timeout (seconds)"><input type="number" min={1} max={300} value={h.timeout ?? 30} onChange={(e) => setH({ timeout: Number(e.target.value) || 30 })} /></Field>
  </>
}

function PythonSection({ d, set, ctx, params }) {
  const [args, setArgs] = useState(() => JSON.stringify(Object.fromEntries(params.filter((p) => p.name).map((p) => [p.name, p.type === 'string' ? '' : null])), null, 1))
  const [out, setOut] = useState(null)
  const [busy, setBusy] = useState(false)
  async function tryIt() {
    setBusy(true); setOut(null)
    try {
      const state = Object.fromEntries(ctx.variables.map((v) => [v.name, v.default ?? null]))
      setOut(await api.tryPython({ code: d.code, args: JSON.parse(args || '{}'), state, timeout: d.timeout || 20 }))
    } catch (e) { setOut({ ok: false, error: e.message }) }
    setBusy(false)
  }
  return <>
    <div className="step"><span>2</span>Code</div>
    <div className="tiny">Define <code>run(args, state)</code> and return the result (any JSON value). It runs in a separate Python process with the backend’s packages; <code>print</code> output is ignored.</div>
    <textarea className="mono code-area" rows={10} spellCheck={false} value={d.code || ''} onChange={(e) => set({ code: e.target.value })}
      onKeyDown={(e) => { if (e.key === 'Tab') { e.preventDefault(); const el = e.target, at = el.selectionStart; set({ code: el.value.slice(0, at) + '    ' + el.value.slice(el.selectionEnd) }); requestAnimationFrame(() => { el.selectionStart = el.selectionEnd = at + 4 }) } }} />
    <Field label="Timeout (seconds)"><input type="number" min={1} max={300} value={d.timeout ?? 20} onChange={(e) => set({ timeout: Number(e.target.value) || 20 })} /></Field>
    <details className="more-box">
      <summary>Try it <small>with sample inputs and the starting variables</small></summary>
      <textarea className="mono" rows={3} value={args} onChange={(e) => setArgs(e.target.value)} />
      <button disabled={busy} onClick={tryIt}>{busy ? 'Running…' : '▶ Run'}</button>
      {out && (out.ok ? <pre className="raw">{JSON.stringify(out.result, null, 2)}{`\n\n(${out.ms} ms)`}</pre> : <div className="error-box">{out.error}</div>)}
    </details>
  </>
}

function McpServerSection({ d, set }) {
  const sv = d.server || {}
  const setS = (patch) => set({ server: { ...sv, ...patch } })
  const stdio = sv.transport === 'stdio'
  const [tools, setTools] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const latest = useRef(0) // answers of an earlier server setting are dropped
  async function load() {
    const call = ++latest.current
    setBusy(true); setErr('')
    try {
      const found = (await api.mcpTools(sv)).tools
      if (call === latest.current) setTools(found)
    } catch (e) {
      if (call === latest.current) { setErr(e.message); setTools(null) }
    }
    if (call === latest.current) setBusy(false)
  }
  // A URL is listed by itself; a local command only runs when asked to.
  const address = JSON.stringify(sv)
  useEffect(() => {
    latest.current++
    setTools(null); setErr(''); setBusy(false)
    if (stdio || !/^https?:\/\/\S+/.test(sv.url || '')) return
    const timer = setTimeout(load, 500)
    return () => clearTimeout(timer)
  }, [address])
  function pick(t) {
    // Name and description follow the tool unless they were written by hand.
    const prev = tools.find((x) => x.name === d.mcp_tool)
    const ownName = d.name && d.name !== 'new_tool' && d.name !== slug(d.mcp_tool || '', 'tool')
    const ownText = d.description && d.description !== prev?.description
    set({ mcp_tool: t.name, name: ownName ? d.name : slug(t.name, 'tool'), description: ownText ? d.description : t.description, parameters: t.parameters })
  }
  const missing = tools && d.mcp_tool && !tools.some((t) => t.name === d.mcp_tool)
  return <>
    <div className="step"><span>1</span>MCP server</div>
    <div className="seg" style={{ marginBottom: 8 }}>
      {[['http', 'Streamable HTTP'], ['sse', 'SSE'], ['stdio', 'Local command']].map(([k, l]) => <button key={k} className={(sv.transport || 'http') === k ? 'on' : ''} onClick={() => setS({ transport: k })}>{l}</button>)}
    </div>
    {stdio ? <>
      <Field label="Command" hint="Started by the backend, e.g. npx or uvx."><input className="mono" value={sv.command || ''} placeholder="npx" onChange={(e) => setS({ command: e.target.value })} /></Field>
      <Field label="Arguments" hint="One per line."><textarea className="mono" rows={2} value={(sv.args || []).join('\n')} placeholder="-y&#10;@modelcontextprotocol/server-everything" onChange={(e) => setS({ args: e.target.value.split('\n').filter((x) => x !== '') })} /></Field>
      <Field label="Environment"><Pairs items={sv.env} onChange={(env) => setS({ env })} addLabel="Add variable" namePh="API_KEY" /></Field>
    </> : <>
      <Field label="URL"><input className={`mono ${sv.url ? '' : 'missing'}`} value={sv.url || ''} placeholder="http://localhost:3001/mcp" onChange={(e) => setS({ url: e.target.value })} /></Field>
      <Field label="Headers"><Pairs items={sv.headers} onChange={(headers) => setS({ headers })} addLabel="Add header" namePh="Authorization" /></Field>
    </>}

    <div className="mcp-h">
      <b>Tool to call</b>
      <span className="muted">{busy ? 'Connecting…' : tools ? `${tools.length} on this server` : ''}</span>
      <button className="link" disabled={busy} onClick={load}>⟳ {tools ? 'Refresh' : 'Load tools'}</button>
    </div>
    {err && <div className="error-box">{err}</div>}
    {missing && <div className="error-box">The server has no tool called <code>{d.mcp_tool}</code>. Pick another one.</div>}
    <div className="mcp-tools" role="radiogroup" aria-label="Tool to call">
      {tools ? tools.map((t) => {
        const on = t.name === d.mcp_tool
        return <button key={t.name} type="button" role="radio" aria-checked={on} className={`mcp-tool ${on ? 'on' : ''}`} onClick={() => { if (!on) pick(t) }}>
          <span className="dot" />
          <span className="grow">
            <code>{t.name}</code>
            {t.description && <small>{t.description}</small>}
            <small>{t.parameters.length ? `Inputs: ${t.parameters.map((p) => p.name).join(', ')}` : 'No inputs'}</small>
          </span>
          {on && <em>Selected</em>}
        </button>
      }) : d.mcp_tool ? <div className="mcp-tool on">
        <span className="dot" />
        <span className="grow"><code>{d.mcp_tool}</code><small>Load the tools to see the others.</small></span>
        <em>Selected</em>
      </div> : <div className="tiny">No tool picked yet.</div>}
    </div>
  </>
}

const KB_OPS = { eq: 'is', neq: 'is not', in: 'is one of', not_in: 'is not one of', gt: '>', gte: '≥', lt: '<', lte: '≤' }

// A tool that searches a knowledge base: what the base says, plus this agent's own settings.
function KnowledgeToolEditor({ d, set, ctx, id }) {
  const kb = ctx.kbs.find((k) => k.id === d.kb_id)
  const fields = Object.keys(kb?.fields || {})
  return <>
    <div className="hint-box">
      {kb ? <><b>📚 {kb.name}</b> · {kb.count} records<br /><code>{kb.tool_name}</code>: {kb.description || <span className="warn">no “when to search” text yet</span>}</>
        : <span className="warn">This knowledge base no longer exists.</span>}
    </div>
    <button className="link" onClick={ctx.openKbs}>Edit the knowledge base</button>
    <div className="row">
      <Field label="Results" hint="Empty = the base’s value"><input type="number" min={1} max={20} value={d.top_k ?? ''} placeholder={kb?.top_k} onChange={(e) => set({ top_k: e.target.value === '' ? null : Number(e.target.value) })} /></Field>
      <Field label="Min. similarity" hint="0–1"><input type="number" min={0} max={1} step={0.05} value={d.threshold ?? ''} placeholder={kb?.threshold} onChange={(e) => set({ threshold: e.target.value === '' ? null : Number(e.target.value) })} /></Field>
    </div>
    <Field label="Filters" hint="Only records whose field matches. A value that renders empty skips the filter.">
      <List items={d.filters || []} onChange={(filters) => set({ filters })} addLabel="Add filter"
        make={() => ({ field: fields[0] || '', op: 'eq', value: '' })}
        render={(f, sf) => <div className="row">
          <select value={f.field} onChange={(e) => sf({ field: e.target.value })}>
            <option value="">field…</option>{fields.map((x) => <option key={x}>{x}</option>)}
            {f.field && !fields.includes(f.field) && <option>{f.field}</option>}
          </select>
          <select value={f.op} onChange={(e) => sf({ op: e.target.value })} style={{ width: 100, flex: 'none' }}>
            {Object.entries(KB_OPS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
          <input className="mono" list={`kbv-${f.field}`} value={f.value} placeholder="{{ state.segment }}" onChange={(e) => sf({ value: e.target.value })} />
          <datalist id={`kbv-${f.field}`}>{(kb?.fields?.[f.field]?.values || []).map((v) => <option key={v} value={v} />)}</datalist>
        </div>} />
    </Field>
    <AfterCall d={d} set={set} ctx={ctx} step={1} inputs={['query']} />
    <Offered d={d} set={set} ctx={ctx} id={id} />
  </>
}

function GlossaryEditor({ d, set }) {
  return <List items={d.terms || []} onChange={(terms) => set({ terms })} addLabel="Add term"
    make={() => ({ name: '', description: '', synonyms: '' })}
    render={(t, st) => <div className="var-edit">
      <input placeholder="term, e.g. FAST" value={t.name} onChange={(e) => st({ name: e.target.value })} />
      <textarea rows={2} placeholder="what it means" value={t.description} onChange={(e) => st({ description: e.target.value })} />
      <input placeholder="also called (comma separated)" value={Array.isArray(t.synonyms) ? t.synonyms.join(', ') : t.synonyms || ''} onChange={(e) => st({ synonyms: e.target.value })} />
    </div>} />
}

function ContextValueEditor({ d, set, ctx }) {
  return <>
    <Field label="Name"><input value={d.name || ''} placeholder="customer_tier" onChange={(e) => set({ name: e.target.value })} /></Field>
    <Field label="Value" hint="Rendered each turn."><JText rows={2} value={d.value} onChange={(value) => set({ value })} variables={ctx.readable} extra={SYS} /></Field>
    <Field label="Description"><input value={d.description || ''} onChange={(e) => set({ description: e.target.value })} /></Field>
  </>
}

const EDITORS = {
  state: StateEditor, agent: AgentEditor, llm: LLMEditor, router: RouterEditor, response: () => <div className="muted">Nothing to set: the turn ends here.</div>, replies: RepliesEditor,
  set_state: SetStateEditor, human_input: HumanInputEditor,
  instruction: InstructionEditor, condition: ConditionEditor, tool: ToolEditor,
  glossary: GlossaryEditor, context_value: ContextValueEditor,
}

export default function NodeEditor({ node, onChange, onClose, ctx }) {
  const def = ALL_DEFS[node.type]
  const Editor = EDITORS[node.type]
  const set = (patch) => onChange(node.id, patch)
  const issues = node.data._issues || []
  return <div className="editor" onKeyDown={(e) => e.stopPropagation()}>
    <div className="editor-h" style={{ borderColor: def.color }}>
      <span>{def.icon} {def.label}</span>
      <button className="x big" onClick={onClose}>×</button>
    </div>
    <div className="editor-b">
      {issues.map((i, k) => <div key={k} className={i.level === 'error' ? 'error-box' : 'warn-box'}>⚠ {i.message}</div>)}
      {!['tool'].includes(node.type) && <Field label="Title"><input value={node.data.title || ''} onChange={(e) => set({ title: e.target.value })} /></Field>}
      <div className="tiny help">{node.data.kind === 'knowledge' ? 'The agent searches this base when it needs to. Not connected → always available.' : def.help}</div>
      <Editor d={node.data} set={set} ctx={ctx} id={node.id} />
      {FLOW_DEFS[node.type] && node.type !== 'response' && <div className="tiny" style={{ marginTop: 14 }}>Output: <code>state.{outputName(node.id)}</code></div>}
    </div>
  </div>
}
