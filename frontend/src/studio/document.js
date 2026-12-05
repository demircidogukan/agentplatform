import { flowLayout, layout, needsLayout } from '../layout.js'

export const EMPTY = { nodes: [], edges: [] }

// ── the project document ↔ what React Flow shows ────────────────────────────

export const canvasOf = (p, level) => (level ? p.flow.nodes.find((n) => n.id === level)?.data?.canvas || EMPTY : p.flow)
export const withCanvas = (p, level, c) => (level
  ? { ...p, flow: { ...p.flow, nodes: p.flow.nodes.map((n) => (n.id === level ? { ...n, data: { ...n.data, canvas: c } } : n)) } }
  : { ...p, flow: { ...p.flow, ...c } })

const cleanData = (d) => Object.fromEntries(Object.entries(d || {}).filter(([k]) => !k.startsWith('_')))
const cleanNode = (n) => ({ id: n.id, type: n.type, position: n.position || { x: 0, y: 0 }, data: cleanData(n.data) })
const cleanEdge = (e) => {
  const out = { id: e.id, source: e.source, target: e.target }
  if (e.sourceHandle) out.sourceHandle = e.sourceHandle
  if (e.targetHandle) out.targetHandle = e.targetHandle
  if (e.data && Object.keys(e.data).length) out.data = e.data
  return out
}
const cleanCanvas = (c) => ({ nodes: (c?.nodes || []).map(cleanNode), edges: (c?.edges || []).map(cleanEdge) })

// A removed route takes its dot with it, so its connection would stay in the project unseen.
export function dropDeadRouteEdges(c) {
  const handles = new Map(c.nodes.filter((n) => n.type === 'router')
    .map((n) => [n.id, new Set([...(n.data.routes || []).map((r) => r.id), 'else'])]))
  const edges = c.edges.filter((e) => !handles.has(e.source) || handles.get(e.source).has(e.sourceHandle))
  return edges.length === c.edges.length ? c : { ...c, edges }
}

// What is saved: no React Flow view state (selected, measured…), agent canvases cleaned too.
export function toSaved(p) {
  const flow = cleanCanvas(p.flow)
  flow.nodes = flow.nodes.map((n) => (n.type === 'agent' ? { ...n, data: { ...n.data, canvas: cleanCanvas(n.data.canvas) } } : n))
  return { id: p.id, name: p.name, description: p.description || '', interactive: p.interactive !== false, flow, updated_at: p.updated_at }
}

// Hand-written projects may have no positions: lay them out once on open.
export function withLayout(p) {
  let out = p
  if (needsLayout(p.flow.nodes)) {
    const pos = flowLayout(p.flow.nodes, p.flow.edges)
    out = { ...out, flow: { ...out.flow, nodes: out.flow.nodes.map((n) => (pos[n.id] ? { ...n, position: pos[n.id] } : n)) } }
  }
  out = {
    ...out, flow: {
      ...out.flow, nodes: out.flow.nodes.map((n) => {
        const c = n.type === 'agent' ? n.data.canvas || EMPTY : null
        if (!c) return n
        const nodes = c.nodes.map((x) => ({ ...x, position: x.position || { x: 0, y: 0 } }))
        if (!needsLayout(nodes)) return { ...n, data: { ...n.data, canvas: { edges: c.edges || [], nodes } } }
        const pos = layout(nodes, c.edges || [])
        return { ...n, data: { ...n.data, canvas: { edges: c.edges || [], nodes: nodes.map((x) => ({ ...x, position: pos[x.id] })) } } }
      }),
    },
  }
  return out
}
