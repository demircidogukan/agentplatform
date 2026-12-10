import { useMemo } from 'react'
import { MarkerType } from '@xyflow/react'
import { EDGE_KINDS, agentEdgeMeaning, scopeOf, setters } from '../nodes/index.js'
import { toolView } from '../logic.js'

// The open canvas as React Flow draws it: issues, the last test turn and connection kinds laid
// over the saved boxes and connections (all `_`-prefixed view data, never saved).
export function useCanvasView({ canvas, level, issues, turn, agentTurn, openCanvas, kbById, interactive, catalog, setEdgeKind }) {
  const viewNodes = useMemo(() => canvas.nodes.map((n) => {
    const mine = issues.filter((i) => (level ? i.node === level && i.agent_node === n.id : i.node === n.id && !i.agent_node))
    if (!level && n.type === 'agent') {
      const inside = issues.filter((i) => i.node === n.id && i.agent_node && i.level === 'error').length
      if (inside) mine.push({ level: 'error', message: `${inside} problem${inside > 1 ? 's' : ''} inside — open the canvas` })
    }
    let t = null
    if (!level && turn?.flow?.[n.id]) {
      const f = turn.flow[n.id]
      t = { label: f.status === 'start' ? '● running' : f.status === 'error' ? '⚠ failed' : f.status === 'waiting' ? '✋ waiting' : `✓ ${f.ms ?? ''} ms`, route: turn.routes[n.id] }
    }
    if (level && agentTurn) {
      if (agentTurn.selected[n.id] !== undefined) t = { label: '✓ applied', why: agentTurn.selected[n.id] }
      else if (n.type === 'tool' && agentTurn.tools.has(toolView(n.data, kbById).name)) t = { label: '✓ called' }
    }
    return {
      ...n,
      deletable: n.type !== 'state',
      data: {
        ...n.data, _issues: mine, _turn: t,
        ...(level ? { _scope: scopeOf(n, canvas.nodes, canvas.edges), _setBy: setters(n, canvas.nodes) } : {}),
        ...(n.type === 'agent' ? { _open: openCanvas, _interactive: interactive, _model: catalog.models.find((m) => m.id === n.data.model)?.model,
          _phase: turn?.agents?.[n.id]?.phase || null, _last: turn?.agents?.[n.id]?.last || null, _exit: turn?.agents?.[n.id]?.exit || null,
          _step: turn?.agents?.[n.id]?.step || null, _tool: turn?.agents?.[n.id]?.tool || null, _seen: turn?.agents?.[n.id]?.seen || null } : {}),
      },
    }
  }), [canvas, issues, level, turn, agentTurn, openCanvas, kbById, interactive, catalog])

  // The Response block stretches under everything connected to it.
  const placedNodes = useMemo(() => {
    if (level) return viewNodes
    const byId = Object.fromEntries(viewNodes.map((n) => [n.id, n]))
    return viewNodes.map((n) => {
      if (n.type !== 'response') return n
      const sources = [...new Set(canvas.edges.filter((e) => e.target === n.id).map((e) => e.source))].map((id) => byId[id]).filter(Boolean)
      if (!sources.length) return { ...n, selectable: false, deletable: false, selected: false }
      const w = (s) => s.measured?.width || 250
      const x = Math.min(...sources.map((s) => s.position.x))
      const width = Math.max(...sources.map((s) => s.position.x + w(s))) - x
      const y = Math.max(...sources.map((s) => s.position.y + (s.measured?.height || 150))) + 70
      const slots = sources.map((s) => ({ id: s.id, left: s.position.x + w(s) / 2 - x }))
      // The Response bar is mandatory: not selectable, not deletable, not draggable.
      return { ...n, position: { x, y }, draggable: false, selectable: false, deletable: false, selected: false, data: { ...n.data, _width: width, _slots: slots } }
    })
  }, [viewNodes, canvas.edges, level])

  const viewEdges = useMemo(() => {
    const byId = Object.fromEntries(canvas.nodes.map((n) => [n.id, n]))
    return canvas.edges.map((e) => {
      const a = byId[e.source], b = byId[e.target]
      let kind, label, onKind, lane
      if (!level) {
        if (a?.type === 'router') {
          kind = 'route'
          // Outer dots turn first, so the lines of one router don't run on top of each other.
          const ids = [...(a.data.routes || []).map((r) => r.id), 'else']
          const i = Math.max(0, ids.indexOf(e.sourceHandle))
          lane = Math.min(i, ids.length - 1 - i)
        } else if (a?.type === 'agent' && e.sourceHandle === 'select') {
          kind = 'exit'
          // No label: the conditions live in Select's settings; a Router after it reads state.exit.
        } else kind = 'next'
      } else {
        const m = agentEdgeMeaning(a?.type, b?.type)
        if (m === 'link') { kind = e.data?.kind || 'requires'; onKind = setEdgeKind } else kind = m
      }
      let lit
      if (turn) {
        if (!level) {
          const ran = turn.flow[e.source] && turn.flow[e.target]
          const routeOk = a?.type !== 'router' || turn.routes[e.source] === e.sourceHandle
          // An agent that left from Select took only that connection.
          const left = a?.type === 'agent' ? turn.agents?.[e.source]?.exit : undefined
          const exitOk = a?.type !== 'agent' || (left ? e.sourceHandle === 'select' : e.sourceHandle !== 'select')
          lit = ran && routeOk && exitOk ? 'new' : 'off'
        } else if (agentTurn) {
          const on = (id) => agentTurn.selected[id] !== undefined || (byId[id]?.type === 'tool' && agentTurn.tools.has(toolView(byId[id].data, kbById).name))
          lit = on(e.source) && on(e.target) ? 'new' : 'off'
        }
      }
      const color = EDGE_KINDS[kind]?.color || '#808086'
      const anchor = !level && b?.type === 'response' ? { targetHandle: `in:${e.source}` } : {}
      return { ...e, ...anchor, type: 'labeled', markerEnd: { type: MarkerType.ArrowClosed, color }, data: { ...e.data, kind, label, onKind, lane, turn: lit, smooth: !level } }
    })
  }, [canvas, level, turn, agentTurn, setEdgeKind, kbById])

  return { viewNodes, placedNodes, viewEdges }
}
