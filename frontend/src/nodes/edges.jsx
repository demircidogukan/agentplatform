import { BaseEdge, EdgeLabelRenderer, getBezierPath, getSmoothStepPath, useReactFlow } from '@xyflow/react'

// What connections mean, and how they are drawn.

export const EDGE_KINDS = {
  next: { label: '', color: '#808086', help: 'Runs next' },
  route: { label: '', color: '#d97706', help: 'Runs when the router picks this route' },
  exit: { label: '', color: '#6d5fd3', help: 'Leaves from the agent’s Select slice, before it answers, when its condition holds (set in the agent’s editor)' },
  uses: { label: 'uses', color: '#10b981', help: 'The instruction may call this tool' },
  only_when: { label: 'only when', color: '#f59e0b', help: 'The instruction applies only while the condition holds' },
  and: { label: 'and', color: '#f59e0b', help: 'The lower condition counts only while the upper one holds too' },
  requires: { label: 'after', color: '#0ea5e9', help: 'The lower instruction applies only while the upper one does' },
  triggers: { label: 'triggers', color: '#6366f1', help: 'When the upper applies, the lower applies too' },
  blocks: { label: 'blocks', color: '#e11d48', help: 'When the upper applies, the lower is switched off' },
  overrides: { label: 'overrides', color: '#9333ea', help: 'When both apply, only the upper is followed' },
}
export const LINK_KINDS = ['requires', 'triggers', 'blocks', 'overrides']

const RULES = ['instruction', 'condition']

// What a connection between two agent-canvas boxes means (mirrors backend/app/nodes/flow/agent/canvas.py).
export function agentEdgeMeaning(a, b) {
  if (RULES.includes(a) && RULES.includes(b)) {
    if (a === 'condition' && b === 'condition') return 'and'
    if (a === 'condition' || b === 'condition') return 'only_when'
    return 'link'
  }
  if ((RULES.includes(a) && b === 'tool') || (RULES.includes(b) && a === 'tool')) return 'uses'
  return null
}

function LabeledEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, markerEnd, data, selected }) {
  const smooth = data?.smooth
  // In the flow, lines turn just below the box they leave and then drop down the target's column.
  const centerY = smooth && targetY > sourceY + 40 ? Math.min(sourceY + 24 + (data?.lane || 0) * 16, targetY - 20) : undefined
  const [path, x, y] = (smooth ? getSmoothStepPath : getBezierPath)({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 14, centerY })
  const { deleteElements } = useReactFlow()
  const kind = EDGE_KINDS[data?.kind] || EDGE_KINDS.next
  const label = data?.label ?? kind.label
  const turn = data?.turn
  return <>
    <BaseEdge id={id} path={path} markerEnd={markerEnd} interactionWidth={22} className={turn ? `turn-${turn}` : ''}
      style={{ stroke: kind.color, strokeWidth: selected || turn === 'new' ? 3 : 2 }} />
    <EdgeLabelRenderer>
      <div className={`edge-label nodrag nopan ${selected ? 'active' : ''} ${label ? '' : 'bare'} ${turn ? `turn-${turn}` : ''}`} title={kind.help}
        style={{ transform: `translate(-50%, -50%) translate(${x}px, ${y}px)`, '--c': kind.color }}>
        {data?.onKind
          ? <select className="edge-kind" value={data.kind} onChange={(e) => data.onKind(id, e.target.value)}>
            {LINK_KINDS.map((k) => <option key={k} value={k}>{EDGE_KINDS[k].label}</option>)}
          </select>
          : label}
        <button title="Remove connection" onClick={() => deleteElements({ edges: [{ id }] })}>×</button>
      </div>
    </EdgeLabelRenderer>
  </>
}

export const edgeTypes = { labeled: LabeledEdge }
