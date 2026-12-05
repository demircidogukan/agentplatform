import { Handle, Position, useReactFlow } from '@xyflow/react'

// What every box on a canvas is made of. A box type passes its own def (label, icon, color, dots).

export const clip = (s, n = 110) => ((s || '').length > n ? s.slice(0, n).trimEnd() + '…' : (s || ''))

// {{ state.x }} shown as a chip instead of raw Jinja.
export function Pretty({ text, n = 110 }) {
  const parts = clip(text, n).split(/(\{\{[^}]*\}\}|`[^`]+`)/g)
  return <>{parts.map((p, i) => {
    if (p.startsWith('{{')) return <span key={i} className="pill">{p.slice(2, -2).trim().replace(/^state\./, '')}</span>
    if (p.startsWith('`')) return <code key={i}>{p.slice(1, -1)}</code>
    return p
  })}</>
}

export const Line = ({ k, children }) => <div className="kv"><span>{k}</span><div>{children}</div></div>

export function Shell({ id, def, data, selected, children, extraHandles, noTarget, boxWidth }) {
  const dots = def.dots || { in: true, out: true }
  const { deleteElements } = useReactFlow()
  const turn = data._turn
  const issues = data._issues || []
  const err = issues.find((i) => i.level === 'error')
  return (
    <div className={`fnode ${selected ? 'sel' : ''} ${err ? 'err' : ''} ${turn ? 'turn-on' : ''}`} style={{ '--c': def.color, width: boxWidth }}>
      {!noTarget && <Handle type="target" position={Position.Top} isConnectable={dots.in} className={dots.in ? '' : 'dot-off'} />}
      {def.type !== 'state' && <button className="node-x" title="Delete" onClick={(e) => { e.stopPropagation(); deleteElements({ nodes: [{ id }] }) }}>×</button>}
      <div className="fnode-head"><span className="fnode-icon">{def.icon}</span><span className="fnode-kind">{def.label}</span>
        <span className="fnode-tail">
          {turn && <span className="turn-badge" title={turn.why || 'Took part in the last test-chat turn'}>{turn.label || '✓ This turn'}</span>}
          <span className="fnode-id" title="Node id — use it as state.nodes.<id>">{id}</span>
        </span></div>
      {data.title && <div className="fnode-title">{data.title}</div>}
      <div className="fnode-body">{children}</div>
      {data._scope && <div className={`fnode-scope ${data._scope.warn ? 'warn' : ''}`}>{data._scope.text}</div>}
      {issues.length > 0 && <div className={`fnode-err ${err ? '' : 'soft'}`}>{issues.slice(0, 3).map((i, k) => <div key={k}>⚠ {i.message}</div>)}</div>}
      {extraHandles || <Handle type="source" position={Position.Bottom} isConnectable={dots.out} className={dots.out ? '' : 'dot-off'} />}
    </div>
  )
}

// Boxes with one dot per route or reply grow sideways so each column stays readable.
export const columns = (count) => Math.max(260, count * 118 + 24)
