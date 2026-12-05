import { useEffect } from 'react'
import { Handle, Position, useUpdateNodeInternals } from '@xyflow/react'
import { uid } from '../../../logic.js'
import { JText, SYS } from '../../../editors/widgets.jsx'
import { Pretty, Shell, columns } from '../../shared.jsx'

const def = {
  type: 'replies', order: 6, speaks: true, endsTurn: true,
  label: 'Replies', icon: '🗂️', color: '#0e7490',
  hint: 'Several fixed replies in one box',
  help: 'One fixed text per row, each with its own dot. Connect a router route to the row it should answer with. The turn ends after it.',
  data: () => ({ title: 'Replies', replies: [{ id: uid('reply'), label: 'Reply 1', text: '' }] }),
}

function Box(p) {
  const rows = p.data.replies || []
  const update = useUpdateNodeInternals()
  const key = rows.map((r) => r.id).join()
  useEffect(() => { update(p.id) }, [key, p.id, update])
  return <Shell {...p} def={def} noTarget boxWidth={columns(rows.length)}>
    <div className="replies">
      {rows.map((r, i) => <div key={r.id} className="reply">
        {/* on the box's top edge, above its column, so the line doesn't run across the title */}
        <Handle type="target" position={Position.Top} id={r.id} className="reply-dot" style={{ left: `${((i + 0.5) / rows.length) * 100}%` }} />
        <span className="route-l">{r.label || `Reply ${i + 1}`}</span>
        {r.text ? <span className="quote">“<Pretty text={r.text} n={70} />”</span> : <span className="warn">No text yet</span>}
      </div>)}
      {!rows.length && <div className="warn">No replies yet</div>}
    </div>
  </Shell>
}

function Editor({ d, set, ctx }) {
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

export default { ...def, Box, Editor }
