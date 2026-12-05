import { useState } from 'react'
import { api } from '../../../api.js'
import { fieldCatalog } from '../../../logic.js'
import { Conditions, Field, JText, Pairs, Updates } from '../../../editors/widgets.jsx'

// The parts of the tool editor that depend on its kind.

export function AfterCall({ d, set, ctx, step, inputs }) {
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

export function MockCases({ d, set, ctx, params, argChips }) {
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

export function HttpSection({ d, set, ctx, argChips }) {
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

export function PythonSection({ d, set, ctx, params }) {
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
