import dagre from '@dagrejs/dagre'

// Top-to-bottom layout. `measured` maps node id → {width, height} when React Flow knows it.
export function layout(nodes, edges, measured = {}) {
  const g = new dagre.graphlib.Graph()
  g.setGraph({ rankdir: 'TB', nodesep: 60, ranksep: 80, marginx: 20, marginy: 20 })
  g.setDefaultEdgeLabel(() => ({}))
  for (const n of nodes) {
    const m = measured[n.id] || {}
    g.setNode(n.id, { width: m.width || 260, height: m.height || 150 })
  }
  for (const e of edges) if (g.hasNode(e.source) && g.hasNode(e.target)) g.setEdge(e.source, e.target)
  dagre.layout(g)
  const out = {}
  for (const n of nodes) {
    const p = g.node(n.id)
    const m = measured[n.id] || {}
    out[n.id] = { x: p.x - (m.width || 260) / 2, y: p.y - (m.height || 150) / 2 }
  }
  return out
}

// True when the boxes have no saved positions (e.g. a hand-written project file).
export const needsLayout = (nodes) => nodes.length > 1 && nodes.every((n) => !n.position || (n.position.x === 0 && n.position.y === 0))

// The flow is laid out as a tree: every branch gets its own column, ordered like the dots it leaves
// from, so boxes never overlap and branches don't cross. A box reached from several places takes
// its column from the highest of them (the first branch that leads there), so that branch keeps a
// clear lane down to it; its row is still below all of them. The Response bar places itself, so it
// is left out.
export function flowLayout(nodes, edges, measured = {}) {
  const GAP_X = 50
  const GAP_Y = 100
  const boxes = nodes.filter((n) => n.type !== 'response')
  const byId = Object.fromEntries(boxes.map((n) => [n.id, n]))
  const links = edges.filter((e) => byId[e.source] && byId[e.target])
  const width = (id) => measured[id]?.width || 260
  const height = (id) => measured[id]?.height || 150

  // Position of the dot an edge leaves from, left to right.
  const dot = (e) => {
    const n = byId[e.source]
    if (n.type !== 'router') return 0
    const ids = [...(n.data.routes || []).map((r) => r.id), 'else']
    return ids.indexOf(e.sourceHandle)
  }

  // Depth = longest path from a box nothing leads to (loops are cut).
  const depth = {}
  const walking = new Set()
  const depthOf = (id) => {
    if (depth[id] !== undefined) return depth[id]
    walking.add(id)
    const above = links.filter((e) => e.target === id && !walking.has(e.source)).map((e) => depthOf(e.source) + 1)
    walking.delete(id)
    return (depth[id] = Math.max(0, ...above))
  }
  boxes.forEach((n) => depthOf(n.id))

  const parent = {}
  for (const e of links) {
    if (depth[e.source] < depth[e.target] && (!parent[e.target] || depth[e.source] < depth[parent[e.target]])) parent[e.target] = e.source
  }
  const children = (id) => [...new Set(links.filter((e) => e.source === id && parent[e.target] === id)
    .sort((a, b) => dot(a) - dot(b)).map((e) => e.target))]

  // An Agent's reply runs straight down from its bottom dot to the Response bar, and what follows its
  // Select dot leaves from the left. So the boxes after an Agent go wholly left of its middle, with a
  // free lane under it for the reply line; the span stays centred, so the right half is kept empty.
  const LANE = 40
  const sideways = (id) => byId[id].type === 'agent'
  const used = (kids) => kids.reduce((sum, k) => sum + span[k], 0) + GAP_X * Math.max(0, kids.length - 1)

  const span = {}
  const spanOf = (id) => {
    const kids = children(id)
    kids.forEach(spanOf)
    const below = !kids.length ? 0 : sideways(id) ? 2 * (used(kids) + GAP_X + LANE / 2) : used(kids)
    return (span[id] = Math.max(width(id), below))
  }

  const rows = []
  boxes.forEach((n) => { rows[depth[n.id]] = Math.max(rows[depth[n.id]] || 0, height(n.id)) })
  const top = rows.reduce((acc, h, i) => [...acc, i ? acc[i - 1] + rows[i - 1] + GAP_Y : 0], [])

  const out = {}
  const place = (id, left) => {
    out[id] = { x: left + (span[id] - width(id)) / 2, y: top[depth[id]] }
    const kids = children(id)
    const middle = left + span[id] / 2
    let x = sideways(id) ? middle - LANE / 2 - GAP_X - used(kids) : middle - used(kids) / 2
    for (const k of kids) { place(k, x); x += span[k] + GAP_X }
  }
  let left = 0
  for (const n of boxes) if (!parent[n.id]) { spanOf(n.id); place(n.id, left); left += span[n.id] + GAP_X }
  return out
}
