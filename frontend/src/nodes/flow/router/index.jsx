import { Handle, Position } from '@xyflow/react'
import { describeRows, fieldCatalog, uid } from '../../../logic.js'
import { Conditions, Examples, Field, JText, ModelSelect, Threshold } from '../../../editors/widgets.jsx'
import { Line, Shell, clip, columns } from '../../shared.jsx'

const def = {
  type: 'router', order: 3,
  label: 'Router', icon: '🔀', color: '#d97706', dots: { in: true, out: false },
  hint: 'Picks the next box',
  help: 'Each route has its own connection dot. Check variables: the first route whose condition is true wins. AI decides: a model picks the route that fits. Similarity: the route with the closest example message wins. Nothing fits → “else”.',
  data: () => ({ title: 'Router', mode: 'rules', routes: [{ id: 'route_1', label: 'Route 1', expression: '', description: '', conditions: [], match: 'all' }], model: null }),
}

function Box(p) {
  const d = p.data
  const routes = [...(d.routes || []), { id: 'else', label: 'else' }]
  return <Shell {...p} def={def} extraHandles={<></>} boxWidth={columns(routes.length)}>
    <Line k="Decides">{d.mode === 'llm' ? 'AI decides' : d.mode === 'similarity' ? 'Similarity' : 'Check variables'}</Line>
    <div className="routes">
      {routes.map((r) => <div key={r.id} className={`route ${r.id === 'else' ? 'else' : ''} ${d._turn?.route === r.id ? 'chosen' : ''}`}>
        <span className="route-l">{r.label || r.id}</span>
        {r.id !== 'else' && <span className="route-d">{d.mode === 'llm' ? clip(r.description, 46) : d.mode === 'similarity' ? clip((r.examples || []).filter(Boolean).join(' · '), 46) || '—' : (describeRows(r.conditions, r.match) || clip(r.expression, 46) || '—')}</span>}
        <Handle type="source" position={Position.Bottom} id={r.id} className="route-dot" />
      </div>)}
    </div>
  </Shell>
}

function Editor({ d, set, ctx }) {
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
          ? <JText rows={2} placeholder="When to choose it, e.g. lost or stolen cards, card limits" value={r.description || ''} onChange={(description) => setRoute(i, { description })} variables={ctx.readable} hint={false} />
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

export default { ...def, Box, Editor }
