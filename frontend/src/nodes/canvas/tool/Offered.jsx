import { fieldCatalog, uid } from '../../../logic.js'
import { Conditions, Examples, Field, JText, Threshold } from '../../../editors/widgets.jsx'

// When the model is offered the tool: Always, a check of its own (the same modes as a
// Condition box), or In sections: while one of the sections connected to it is in the
// prompt (the section's own conditions apply then). The agent always has every tool; a
// closed one is left out of the model call. Connections are canvas edges; an "always"
// tool with connections is treated as "section" (older projects).
export default function Offered({ d, set, ctx, id }) {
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
      <JText rows={2} value={g.condition || ''} onChange={(condition) => setGate({ condition })} variables={ctx.readable} />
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
