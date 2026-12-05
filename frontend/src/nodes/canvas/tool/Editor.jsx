import { slug } from '../../../logic.js'
import { Check, Field, List, TYPES } from '../../../editors/widgets.jsx'
import KnowledgeToolEditor from './Knowledge.jsx'
import McpServerSection from './McpServer.jsx'
import Offered from './Offered.jsx'
import { AfterCall, HttpSection, MockCases, PythonSection } from './sections.jsx'
import { TOOL_KINDS } from './kinds.js'

export default function ToolEditor({ d, set, ctx, id }) {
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
