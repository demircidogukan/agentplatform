import { Field, List } from '../../../editors/widgets.jsx'
import Offered from './Offered.jsx'
import Progress from './Progress.jsx'
import { AfterCall } from './sections.jsx'

const KB_OPS = { eq: 'is', neq: 'is not', in: 'is one of', not_in: 'is not one of', gt: '>', gte: '≥', lt: '<', lte: '≤' }

// A tool that searches a knowledge base: what the base says, plus this agent's own settings.
export default function KnowledgeToolEditor({ d, set, ctx, id }) {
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
    <Progress d={d} set={set} />
    <AfterCall d={d} set={set} ctx={ctx} step={1} inputs={['query']} />
    <Offered d={d} set={set} ctx={ctx} id={id} />
  </>
}
