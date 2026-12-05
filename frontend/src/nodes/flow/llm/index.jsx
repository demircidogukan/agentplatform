import { slug } from '../../../logic.js'
import { Check, Field, JText, List, ModelSelect, SYS, TYPES } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'llm', order: 2,
  label: 'LLM call', icon: '✨', color: '#0072c6',
  hint: 'One prompt → text or JSON fields',
  help: 'Runs one prompt. The text or JSON fields are the box’s output; use Set variables to keep a value in a variable. It never answers the user.',
  data: () => ({ title: 'LLM call', model: null, system: '', prompt: '', include_history: false, output: 'text', fields: [] }),
}

function Box(p) {
  const d = p.data
  return <Shell {...p} def={def}>
    <div className="desc"><Pretty text={d.prompt} n={90} /></div>
    {d.output === 'json' && <Line k="Output">{(d.fields || []).map((f) => <span key={f.name} className="pill">{f.name}</span>)}</Line>}
  </Shell>
}

function Editor({ d, set, ctx }) {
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

export default { ...def, Box, Editor }
