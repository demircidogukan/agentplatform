import { USER_MESSAGE, slug } from '../../../logic.js'
import { List, TYPES } from '../../../editors/widgets.jsx'
import { Line, Shell } from '../../shared.jsx'

const def = {
  type: 'state', order: 0,
  label: 'State', icon: '▶', color: '#12805c', dots: { in: false, out: true },
  hint: 'The flow’s variables',
  help: 'Every message runs the flow from here. Declare the variables the flow keeps per conversation.',
  data: () => ({ title: 'State', variables: [] }),
}

function Box(p) {
  const vars = p.data.variables || []
  return <Shell {...p} def={def}>
    {vars.length > 0
      ? <Line k="Variables">{vars.filter((v) => v.name).map((v) => <span key={v.name} className="pill" title={`${v.type}${v.default !== undefined && v.default !== '' ? ` = ${v.default}` : ''}`}>{v.name}</span>)}</Line>
      : <div className="muted">No variables yet</div>}
    <Line k="Built in"><span className="pill" title={USER_MESSAGE.description}>{USER_MESSAGE.name}</span></Line>
  </Shell>
}

function Editor({ d, set }) {
  const vars = d.variables || []
  return <>
    <div className="hint-box">Variables live for the whole conversation. Set variables boxes and tools change them; every box can read them. A test chat can override their starting values.</div>
    <div className="section-h">Built in</div>
    <div className="tiny" style={{ marginBottom: 12 }}><code>state.{USER_MESSAGE.name}</code>: {USER_MESSAGE.description}. Always there, boxes can only read it.</div>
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

export default { ...def, Box, Editor }
