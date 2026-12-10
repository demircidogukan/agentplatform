// Box types. Each one is a folder with an index.jsx whose default export is its def:
//   type, order (place in the palette), label, icon, color, dots, hint, help,
//   data()  the settings of a new box (field names match backend/app/nodes/<canvas>/<type>/),
//   Box     how it looks on the canvas,  Editor  its side panel,
//   optional: scope(), titleField, helpFor(), output,
//   flow rules (twins of `speaks` / `ends_turn` on the backend box):
//     speaks    talks to a user: not offered in non-interactive projects,
//     endsTurn  in an interactive project only the Response block may follow it.
// Adding a box type = adding a folder here and its twin under backend/app/nodes/.
//
//   flow/    the project's LangGraph flow (state, agent, llm, router, …)
//   canvas/  inside one Agent box: what guides it (instruction, condition, tool, …)

const load = (modules, canvas) => Object.fromEntries(Object.values(modules)
  .map((m) => ({ ...m.default, canvas }))
  .sort((a, b) => a.order - b.order)
  .map((def) => [def.type, def]))

export const FLOW_DEFS = load(import.meta.glob('./flow/*/index.jsx', { eager: true }), 'flow')
export const AGENT_DEFS = load(import.meta.glob('./canvas/*/index.jsx', { eager: true }), 'agent')
export const ALL_DEFS = { ...FLOW_DEFS, ...AGENT_DEFS }

// Boxes that talk to a user: not offered in non-interactive projects.
export const SPEAKING = Object.values(FLOW_DEFS).filter((def) => def.speaks).map((def) => def.type)

export const nodeTypes = Object.fromEntries(Object.values(ALL_DEFS).map((def) => [def.type, def.Box]))

export { EDGE_KINDS, LINK_KINDS, agentEdgeMeaning, edgeTypes } from './edges.jsx'
export { setters } from './canvas/condition/index.jsx'

export function flowEdgeAllowed(a, b, interactive = true, handle = null) {
  if (!a || !b || b === 'state' || a === 'response' || !FLOW_DEFS[a] || !FLOW_DEFS[b]) return false
  // A dot that leaves before the box said anything (the Agent's Select slice) may go anywhere.
  if (handle && FLOW_DEFS[a].exitHandles?.includes(handle)) return b !== 'response'
  // An agent or a reply ends the turn.
  return !interactive || !FLOW_DEFS[a].endsTurn || b === 'response'
}

// The “where does this apply” line at the bottom of agent-canvas boxes.
export function scopeOf(node, nodes, edges) {
  const scope = ALL_DEFS[node.type]?.scope
  if (!scope) return null
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]))
  const name = (n) => n.data.title || n.data.name || ALL_DEFS[n.type].label
  const list = (ns) => ns.map(name).join(', ')
  const linked = edges.filter((e) => e.source === node.id || e.target === node.id)
    .map((e) => byId[e.source === node.id ? e.target : e.source]).filter(Boolean)
  return scope({ node, linked, edges, byId, list })
}
