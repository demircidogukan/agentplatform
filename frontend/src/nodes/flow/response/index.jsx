import { useEffect } from 'react'
import { Handle, Position, useUpdateNodeInternals } from '@xyflow/react'

const def = {
  type: 'response', order: 7,
  label: 'Response', icon: '■', color: '#59585f', dots: { in: true, out: false },
  hint: 'Where turns end',
  help: 'The turn ends here. Agents and Replies can only connect to this block. A box with no outgoing connection also ends the turn.',
  data: () => ({ title: 'Response' }),
  output: false, // the turn ends here: nothing reads it
}

// A long bar under everything that answers. `_slots` puts one anchor above each source, so the
// connections drop straight down instead of crowding into one point.
function Box({ id, data, selected }) {
  const slots = data._slots || []
  const update = useUpdateNodeInternals()
  const key = `${data._width}:${slots.map((s) => `${s.id}@${Math.round(s.left)}`).join()}`
  useEffect(() => { update(id) }, [key, id, update])
  const err = (data._issues || []).find((i) => i.level === 'error')
  return <div className={`respbar ${selected ? 'sel' : ''} ${err ? 'err' : ''} ${data._turn ? 'turn-on' : ''}`} style={{ width: data._width || 250 }}>
    <Handle type="target" position={Position.Top} className="resp-drop" />
    {slots.map((s) => <Handle key={s.id} type="target" position={Position.Top} id={`in:${s.id}`} isConnectable={false} className="resp-slot" style={{ left: s.left }} />)}
    <span>■ {data.title || 'Response'}</span><small>the turn ends here</small>
    {err && <small className="resp-err">⚠ {err.message}</small>}
  </div>
}

function Editor() {
  return <div className="muted">Nothing to set: the turn ends here.</div>
}

export default { ...def, Box, Editor }
