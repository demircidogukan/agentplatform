import { useCallback } from 'react'
import { AGENT_DEFS, FLOW_DEFS, agentEdgeMeaning, flowEdgeAllowed } from '../nodes/index.js'
import { nextNodeId, uid } from '../logic.js'
import { canvasOf, dropDeadRouteEdges, withCanvas } from './document.js'

// Every change to the open canvas: React Flow's changesets, new connections, boxes dropped from
// the palette, a box's settings. `level` is the agent whose canvas is open (null = the flow).
export function useCanvasEditing({ canvas, level, selected, setSelected, setProject, setDirty, interactive, flow }) {
  const edit = useCallback((fn, markDirty = true) => {
    setProject((p) => withCanvas(p, level, fn(canvasOf(p, level))))
    if (markDirty) setDirty(true)
  }, [level])

  // React Flow 13 hands over a changeset: changes.applyTo(nodes) applies it.
  const onNodesChange = useCallback((changes) => {
    const list = changes.toArray()
    const real = list.some((c) => c.type === 'remove' || c.type === 'add' || (c.type === 'position' && c.position))
    edit((c) => ({ ...c, nodes: changes.applyTo(c.nodes) }), real)
    for (const c of list) if (c.type === 'remove') {
      if (c.id === selected) setSelected(null)
      // Edges of a removed box go too.
      edit((cv) => ({ ...cv, edges: cv.edges.filter((e) => e.source !== c.id && e.target !== c.id) }))
    }
  }, [edit, selected])
  const onEdgesChange = useCallback((changes) => {
    edit((c) => ({ ...c, edges: changes.applyTo(c.edges) }), changes.toArray().some((c) => c.type === 'remove'))
  }, [edit])

  const typeOf = useCallback((id) => canvas.nodes.find((n) => n.id === id)?.type, [canvas.nodes])
  const isValidConnection = useCallback((c) => {
    if (c.source === c.target) return false
    const a = typeOf(c.source), b = typeOf(c.target)
    if (level) return !!agentEdgeMeaning(a, b)
    if (b === 'replies' && !c.targetHandle) return false
    return !!flowEdgeAllowed(a, b, interactive, c.sourceHandle)
  }, [typeOf, level, interactive])
  const onConnect = useCallback((c) => {
    if (!isValidConnection(c)) return
    edit((cv) => {
      // An exit dot (an Agent's Select) has one connection: a new one replaces the old.
      if (!level && FLOW_DEFS[typeOf(c.source)]?.exitHandles?.includes(c.sourceHandle)) {
        cv = { ...cv, edges: cv.edges.filter((e) => !(e.source === c.source && e.sourceHandle === c.sourceHandle)) }
      }
      if (cv.edges.some((e) => e.source === c.source && e.target === c.target && (e.sourceHandle || null) === (c.sourceHandle || null)
        && (level || (e.targetHandle || null) === (c.targetHandle || null)))) return cv
      const e = { id: uid('e'), source: c.source, target: c.target }
      if (c.sourceHandle) e.sourceHandle = c.sourceHandle
      if (!level && c.targetHandle) e.targetHandle = c.targetHandle
      if (level && agentEdgeMeaning(typeOf(c.source), typeOf(c.target)) === 'link') e.data = { kind: 'requires' }
      return { ...cv, edges: [...cv.edges, e] }
    })
  }, [edit, isValidConnection, level, typeOf])

  const onDrop = useCallback((e) => {
    e.preventDefault()
    const type = e.dataTransfer.getData('application/reactflow')
    const defs = level ? AGENT_DEFS : FLOW_DEFS
    if (!type || !defs[type]) return
    const position = flow.screenToFlowPosition({ x: e.clientX - 125, y: e.clientY - 20 })
    const id = nextNodeId(canvas.nodes, type)
    edit((c) => {
      // An agent or Replies box can only go to the Response block: connect it right away.
      const end = !level && interactive && defs[type].endsTurn && c.nodes.find((n) => n.type === 'response')
      return {
        ...c,
        nodes: [...c.nodes.map((n) => ({ ...n, selected: false })), { id, type, position, data: defs[type].data(), selected: true }],
        edges: end ? [...c.edges, { id: uid('e'), source: id, target: end.id }] : c.edges,
      }
    })
    setSelected(id)
  }, [flow, edit, level, interactive, canvas.nodes])

  const updateNode = useCallback((id, patch) => {
    if (id === level) {  // the agent itself, edited from inside its canvas
      setProject((p) => ({ ...p, flow: { ...p.flow, nodes: p.flow.nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n)) } }))
      setDirty(true)
      return
    }
    edit((c) => {
      const nodes = c.nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n))
      // Connections from a removed route or to a removed reply go with it.
      if (!level && patch.routes) return dropDeadRouteEdges({ ...c, nodes })
      if (level || !patch.replies) return { ...c, nodes }
      const rows = new Set(patch.replies.map((r) => r.id))
      return { ...c, nodes, edges: c.edges.filter((e) => e.target !== id || rows.has(e.targetHandle)) }
    })
  }, [edit, level])

  const setEdgeKind = useCallback((id, kind) => {
    edit((c) => ({ ...c, edges: c.edges.map((e) => (e.id === id ? { ...e, data: { ...e.data, kind } } : e)) }))
  }, [edit])

  return { edit, onNodesChange, onEdgesChange, isValidConnection, onConnect, onDrop, updateNode, setEdgeKind }
}
