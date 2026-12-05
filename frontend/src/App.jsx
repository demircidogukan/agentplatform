import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Background, ControlButton, Controls, MarkerType, MiniMap, ReactFlow, ReactFlowProvider,
  useReactFlow,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import './base.css'
import './app.css'
import './pages.css'
import { api } from './api.js'
import { AGENT_DEFS, ALL_DEFS, EDGE_KINDS, FLOW_DEFS, SPEAKING, agentEdgeMeaning, edgeTypes, flowEdgeAllowed, nodeTypes, scopeOf, setters } from './nodes/index.js'
import NodeEditor from './editors/NodeEditor.jsx'
import AgentBuilder from './AgentBuilder.jsx'
import Chat from './Chat.jsx'
import ModelsModal from './ModelsModal.jsx'
import KnowledgeModal from './KnowledgeModal.jsx'
import Requests from './Requests.jsx'
import Tests from './Tests.jsx'
import ApiDocs from './ApiDocs.jsx'
import ProjectList from './ProjectList.jsx'
import ProjectSwitcher from './ProjectSwitcher.jsx'
import { flowLayout, layout, needsLayout } from './layout.js'
import { uid, nextNodeId, variablesOf, outputsOf, toolView } from './logic.js'

const EMPTY = { nodes: [], edges: [] }

// ── the project document ↔ what React Flow shows ────────────────────────────

const canvasOf = (p, level) => (level ? p.flow.nodes.find((n) => n.id === level)?.data?.canvas || EMPTY : p.flow)
const withCanvas = (p, level, c) => (level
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
function dropDeadRouteEdges(c) {
  const handles = new Map(c.nodes.filter((n) => n.type === 'router')
    .map((n) => [n.id, new Set([...(n.data.routes || []).map((r) => r.id), 'else'])]))
  const edges = c.edges.filter((e) => !handles.has(e.source) || handles.get(e.source).has(e.sourceHandle))
  return edges.length === c.edges.length ? c : { ...c, edges }
}

// What is saved: no React Flow view state (selected, measured…), agent canvases cleaned too.
function toSaved(p) {
  const flow = cleanCanvas(p.flow)
  flow.nodes = flow.nodes.map((n) => (n.type === 'agent' ? { ...n, data: { ...n.data, canvas: cleanCanvas(n.data.canvas) } } : n))
  return { id: p.id, name: p.name, description: p.description || '', interactive: p.interactive !== false, flow, updated_at: p.updated_at }
}

const VIEWS = [
  { id: 'flow', ico: '🧩', label: 'Flow' },
  { id: 'tests', ico: '🧪', label: 'Tests' },
  { id: 'api', ico: '🔌', label: 'API' },
  { id: 'requests', ico: '📜', label: 'Requests' },
]
// Same bar as the views, but these open a dialog over the current view.
const DIALOGS = [
  { id: 'kbs', ico: '📚', label: 'Knowledge', title: 'Knowledge bases of this project' },
  { id: 'models', ico: '⚙️', label: 'Models', title: 'The model list every project picks from' },
]

// Hand-written projects may have no positions: lay them out once on open.
function withLayout(p) {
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

function NewProjectModal({ onCreate, onClose }) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [interactive, setInteractive] = useState(true)
  return <div className="modal-bg" onClick={onClose}>
    <div className="modal small" onClick={(e) => e.stopPropagation()}>
      <div className="modal-h"><b>New project</b><button className="x big" onClick={onClose}>×</button></div>
      <form className="modal-b col" onSubmit={async (e) => { e.preventDefault(); setBusy(true); await onCreate(name.trim(), interactive); setBusy(false) }}>
        <label className="field"><span>Project name</span><input autoFocus value={name} onChange={(e) => setName(e.target.value)} /></label>
        <div className="seg">
          {[[true, 'Interactive'], [false, 'Not interactive']].map(([v, l]) => <button type="button" key={l} className={interactive === v ? 'on' : ''} onClick={() => setInteractive(v)}>{l}</button>)}
        </div>
        <small className="muted">{interactive
          ? 'A conversation with a user. Only an agent or a fixed reply answers, and an agent ends the turn.'
          : 'One input, one run, a result. Nothing talks to a user and nothing streams.'} This can’t be changed later.</small>
        <small className="muted">Starts with State → Agent → Response.</small>
        <button className="primary" disabled={busy || !name.trim()}>{busy ? 'Creating…' : 'Create'}</button>
      </form>
    </div>
  </div>
}

function Studio() {
  const [projects, setProjects] = useState([])
  const [project, setProject] = useState(null)
  const [level, setLevel] = useState(null)        // agent box whose canvas is open; null = the flow
  const [selected, setSelected] = useState(null)  // box id on the open canvas
  const [dirty, setDirty] = useState(false)
  const [issues, setIssues] = useState([])
  const [turn, setTurn] = useState(null)          // the last test-chat turn, lit on the canvas
  const [modal, setModal] = useState(null)
  const [toast, setToast] = useState('')
  const [chatOpen, setChatOpen] = useState(true)
  const [tab, setTab] = useState('editor')       // right panel while a box is selected: editor | chat
  useEffect(() => { setTab('editor') }, [selected])
  const [fitPending, setFitPending] = useState(false)
  const [view, setView] = useState('flow')        // flow | tests | api | requests
  const [catalog, setCatalog] = useState({ models: [], keys: {}, builtin: {} })  // the studio's model list
  const [kbs, setKbs] = useState([])
  const [showConv, setShowConv] = useState(null)  // conversation to open on the Requests page
  const [onList, setOnList] = useState(true)      // the project list (the start page) instead of the editor
  const flow = useReactFlow()

  const reloadProjects = () => api.projects().then(setProjects).catch((e) => setToast(`Backend not reachable: ${e.message}`))
  useEffect(() => { reloadProjects(); api.models().then(setCatalog).catch(() => {}) }, [])
  const reloadKbs = useCallback((id) => api.kbs(id).then(setKbs).catch(() => setKbs([])), [])
  useEffect(() => { if (toast) { const t = setTimeout(() => setToast(''), 3500); return () => clearTimeout(t) } }, [toast])
  useEffect(() => {
    const warn = (e) => { if (dirty) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  async function open(id, force = false) {
    if (!force && dirty && !confirm('You have unsaved changes. Switch anyway?')) return
    const saved = withLayout(await api.project(id))
    const flow = dropDeadRouteEdges(saved.flow)
    const p = { ...saved, flow }
    // Dirty when a leftover connection was dropped, so that saving fixes the stored project.
    setProject(p); setLevel(null); setSelected(null); setDirty(flow !== saved.flow); setTurn(null); setShowConv(null); setOnList(false)
    reloadKbs(id)
    api.validate(id).then((r) => setIssues(r.issues)).catch(() => setIssues([]))
    setFitPending(true)
  }
  // Esc closes the box editor (a modal on top keeps it).
  useEffect(() => {
    if (!selected || modal) return
    const close = (e) => { if (e.key === 'Escape') setSelected(null) }
    window.addEventListener('keydown', close, true)
    return () => window.removeEventListener('keydown', close, true)
  }, [selected, modal])

  // Fit only after React Flow has the new nodes.
  useEffect(() => {
    if (!fitPending) return
    setFitPending(false)
    requestAnimationFrame(() => requestAnimationFrame(() => flow.fitView({ padding: 0.15, duration: 300, maxZoom: 1.1 })))
  }, [fitPending, flow])

  const canvas = project ? canvasOf(project, level) : EMPTY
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
  const interactive = project?.interactive !== false
  const isValidConnection = useCallback((c) => {
    if (c.source === c.target) return false
    const a = typeOf(c.source), b = typeOf(c.target)
    if (level) return !!agentEdgeMeaning(a, b)
    if (b === 'replies' && !c.targetHandle) return false
    return !!flowEdgeAllowed(a, b, interactive)
  }, [typeOf, level, interactive])
  const onConnect = useCallback((c) => {
    if (!isValidConnection(c)) return
    edit((cv) => {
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
      const end = !level && interactive && (type === 'agent' || type === 'replies') && c.nodes.find((n) => n.type === 'response')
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

  const openCanvas = useCallback((id) => { setLevel(id); setSelected(null); setFitPending(true) }, [])
  const listMode = !!level
  const backToFlow = () => { setSelected(level); setLevel(null); setFitPending(true) }

  function autoLayout() {
    const measured = Object.fromEntries(flow.getNodes().map((n) => [n.id, n.measured || {}]))
    const pos = (level ? layout : flowLayout)(canvas.nodes, canvas.edges, measured)
    edit((c) => ({ ...c, nodes: c.nodes.map((n) => (pos[n.id] ? { ...n, position: pos[n.id] } : n)) }))
    setFitPending(true)
  }

  async function save() {
    try {
      const r = await api.saveProject(project.id, toSaved(project))
      setProject((p) => ({ ...p, updated_at: r.project.updated_at }))
      setDirty(false); setIssues(r.issues); reloadProjects()
      return r.issues
    } catch (e) {
      setToast(`Save failed: ${e.message}`)
      throw e
    }
  }

  async function beforeSend() {
    const found = dirty ? await save() : issues
    if (found.some((i) => i.level === 'error')) throw new Error('The flow has errors — see the red boxes.')
  }

  async function createProject(name, interactive) {
    const p = await api.createProject(name, interactive)
    setModal(null); await reloadProjects(); await open(p.id, true)
  }

  function backToList() {
    if (dirty && !confirm('You have unsaved changes. Leave anyway?')) return
    setProject(null); setDirty(false); setLevel(null); setSelected(null); setTurn(null); setShowConv(null); setOnList(true)
    reloadProjects()
  }

  async function deleteProject(id, name) {
    if (!confirm(`Delete “${name}”? Its conversations stay in the database but the flow is gone.`)) return
    try {
      await api.deleteProject(id)
      if (project?.id === id) { setProject(null); setDirty(false); setOnList(true) }
      reloadProjects()
    } catch (e) { setToast(`Delete failed: ${e.message}`) }
  }

  async function exportProject(id) {
    try {
      const p = await api.project(id)
      const url = URL.createObjectURL(new Blob([JSON.stringify(p, null, 2)], { type: 'application/json' }))
      const a = document.createElement('a')
      a.href = url
      a.download = `${id}.json`
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (e) { setToast(`Export failed: ${e.message}`) }
  }

  async function importProject(file) {
    try {
      let data
      try { data = JSON.parse((await file.text()).replace(/^﻿/, '')) } catch { throw new Error('The file is not valid JSON.') }
      if (!data?.flow) throw new Error('Not a project file (no "flow").')
      const name = window.prompt('Name for the imported project:', data.name || file.name.replace(/\.json$/, ''))?.trim()
      if (!name) return
      const p = await api.createProject(name, data.interactive !== false)
      await api.saveProject(p.id, { ...data, id: p.id, name })
      await reloadProjects()
      setToast(`Imported “${name}”.`)
    } catch (err) { alert(`Import failed: ${err.message}`) }
  }

  // ── what React Flow draws ──────────────────────────────────────────────────

  const variables = useMemo(() => (project ? variablesOf(project) : []), [project])
  // What templates and conditions can read: the variables and every box's output.
  const readable = useMemo(() => [...variables, ...outputsOf(project)], [variables, project])
  // The state panel edits the State box's variables.
  const setVariables = useCallback((vars) => {
    setProject((p) => ({ ...p, flow: { ...p.flow, nodes: p.flow.nodes.map((n) => (n.type === 'state' ? { ...n, data: { ...n.data, variables: vars } } : n)) } }))
    setDirty(true)
  }, [])
  const kbById = useMemo(() => Object.fromEntries(kbs.map((k) => [k.id, k])), [kbs])
  const agentTurn = level ? turn?.agents?.[level] : null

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
        ...(n.type === 'agent' ? { _open: openCanvas, _interactive: interactive, _model: catalog.models.find((m) => m.id === n.data.model)?.model } : {}),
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
          lit = ran && routeOk ? 'new' : 'off'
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

  // Tools already set up in other agents of this project, offered with one click.
  const toolCatalog = useMemo(() => {
    const seen = new Map()
    for (const n of project?.flow.nodes || []) if (n.type === 'agent' && n.id !== level)
      for (const t of n.data.canvas?.nodes || []) if (t.type === 'tool' && t.data.name && !seen.has(t.data.name)) seen.set(t.data.name, t)
    return [...seen.values()]
  }, [project, level])
  const flowNode = (id) => project?.flow.nodes.find((n) => n.id === id)
  const editingView = viewNodes.find((n) => n.id === selected)
  // Box titles of the flow and of every agent canvas (instructions, tools…), by id.
  const titles = useMemo(() => {
    const out = {}
    const add = (n) => { const d = n.type === 'tool' ? toolView(n.data, kbById) : n.data; out[n.id] = d?.title || d?.name || d?.when || ALL_DEFS[n.type]?.label || n.id }
    for (const n of project?.flow.nodes || []) {
      add(n)
      for (const x of n.type === 'agent' ? n.data.canvas?.nodes || [] : []) add(x)
    }
    return out
  }, [project, kbById])
  const titleOf = useCallback((id) => titles[id] || id, [titles])
  const globalIssues = issues.filter((i) => !i.node && i.level === 'error')
  const errorCount = issues.filter((i) => i.level === 'error').length
  const defs = level ? AGENT_DEFS : FLOW_DEFS
  const hasState = project?.flow.nodes.some((n) => n.type === 'state')
  const hasResponse = project?.flow.nodes.some((n) => n.type === 'response')
  // Inside an agent: its canvas, so a box's editor can change its connections (a tool's "Only in").
  const ctx = { interactive, variables, readable, models: catalog.models, catalog, kbs, openKbs: () => setModal('kbs'), openCanvas,
    canvas: level ? canvas : null, editCanvas: level ? edit : null }

  // One panel on the right: the selected box's settings and the test chat take turns in it.
  const showEditor = !!editingView && tab === 'editor'
  const panelOpen = chatOpen || !!editingView
  const chatShown = panelOpen && !showEditor
  const openChat = () => { setChatOpen(true); setTab('chat') }
  const closeChat = () => { setChatOpen(false); setSelected(null) }

  return <div className="app">
    <header>
      <div className="h-left">
        <b className="logo"><span className="logo-mark">A</span><span className="logo-text">Agent Studio</span></b>
        {project && !onList && <ProjectSwitcher projects={projects} project={project} onOpen={open} onAll={backToList} onNew={() => setModal('new')} />}
      </div>
      {project && !onList ? <nav className="views">{VIEWS.map((v) => <button key={v.id} className={view === v.id ? 'on' : ''} onClick={() => setView(v.id)} title={v.label}>
        <span className="v-ico">{v.ico}{v.id === 'flow' && errorCount > 0 && <span className="v-badge">{errorCount}</span>}</span><span className="v-label">{v.label}</span>
      </button>)}
        <span className="v-sep" />
        {DIALOGS.map((d) => <button key={d.id} className={modal === d.id ? 'on' : ''} onClick={() => setModal(d.id)} title={d.title}>
          <span className="v-ico">{d.ico}</span><span className="v-label">{d.label}</span>
        </button>)}
      </nav> : <div />}
      <div className="h-right">{project && !onList && <>
        {errorCount > 0 && <span className="status error" title={issues.filter((i) => i.level === 'error').map((i) => i.message).join('\n')}>⚠ {errorCount} error{errorCount > 1 ? 's' : ''}</span>}
        <button className={dirty ? 'primary' : 'saved'} onClick={save} disabled={!dirty}>{dirty ? 'Save' : '✓ Saved'}</button>
        {view === 'flow' && <button className={`chat-toggle ${chatShown ? 'on' : ''}`} onClick={chatShown ? closeChat : openChat}>💬 Test chat</button>}
      </>}</div>
    </header>

    {globalIssues.length > 0 && <div className="banner">{globalIssues.map((e, i) => <div key={i}>⚠ {e.message}</div>)}</div>}
    {toast && <div className="toast">{toast}</div>}

    {onList || !project ? <ProjectList projects={projects} onOpen={open} onNew={() => setModal('new')} onImport={importProject} onExport={exportProject} onDelete={deleteProject} />
      : view === 'tests' ? <Tests projectId={project.id} dirty={dirty} onSave={save} models={catalog.models}
        onShowConversation={(cid) => { setShowConv(cid); setView('requests') }} />
      : view === 'api' ? <ApiDocs projectId={project.id} dirty={dirty} onShowRequests={() => setView('requests')} />
      : view === 'requests' ? <Requests projectId={project.id} openConversation={showConv} onOpened={() => setShowConv(null)} />
      : <main>
      {!level && <aside className="left">
        <div className="sub">{level ? 'Agent' : 'Flow'} <small>drag onto the canvas</small></div>
        {Object.entries(defs).filter(([t]) => !(t === 'state' && hasState) && !(t === 'response' && hasResponse) && (interactive || !SPEAKING.includes(t))).map(([type, def]) => <div key={type} className="palette" draggable style={{ '--c': def.color }} title={def.help}
          onDragStart={(e) => { e.dataTransfer.setData('application/reactflow', type); e.dataTransfer.effectAllowed = 'move' }}>
          <span className="pal-ico">{def.icon}</span><div className="grow"><b>{def.label}</b><small>{def.hint}</small></div><i className="pal-grip">⋮⋮</i>
        </div>)}
      </aside>}

      <section className="canvas" onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'move' }} onDrop={onDrop}>
        <div className="crumbs">
          <button className={level ? 'link' : 'here'} onClick={level ? backToFlow : undefined}>🧩 {project.name}</button>
          {level && <><span>›</span><span className="here">🤖 {flowNode(level)?.data.title || 'Agent'}</span>
            <button className="crumb-btn" onClick={backToFlow}>← Flow</button></>}
        </div>
        {listMode ? <AgentBuilder agent={flowNode(level)} onAgent={(patch) => updateNode(level, patch)} canvas={canvas} edit={edit} onEdit={setSelected} selected={selected}
          agentTurn={agentTurn} kbById={kbById} kbs={kbs} catalog={toolCatalog} variables={readable} issuesOf={(id) => issues.filter((i) => i.node === level && i.agent_node === id)} /> : <ReactFlow
          key={level || 'flow'}
          nodes={placedNodes} edges={viewEdges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
          onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
          onConnect={onConnect} isValidConnection={isValidConnection} connectionMode={level ? 'loose' : 'strict'}
          onNodeClick={(_, n) => { if (n.type !== 'response') setSelected(n.id) }} onPaneClick={() => setSelected(null)}
          onNodeDoubleClick={(_, n) => { if (!level && n.type === 'agent') openCanvas(n.id) }}
          deleteKeyCode={['Delete', 'Backspace']} forceColorMode="light" minZoom={0.1} fitView
        >
          <Background gap={18} />
          <MiniMap pannable zoomable nodeColor={(n) => ALL_DEFS[n.type]?.color || '#dc0005'} maskColor="rgba(244, 244, 249, .7)" />
          <Controls>
            <ControlButton onClick={autoLayout} title="Arrange top to bottom">
              <svg viewBox="0 0 24 24" style={{ fill: 'none', maxWidth: 14, maxHeight: 14 }} stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <rect x="9" y="2" width="6" height="5" rx="1" /><rect x="2" y="17" width="6" height="5" rx="1" /><rect x="16" y="17" width="6" height="5" rx="1" />
                <path d="M12 7v5M5 17v-3h14v3" />
              </svg>
            </ControlButton>
          </Controls>
        </ReactFlow>}
        {turn && <button className="turn-clear" onClick={() => setTurn(null)}>✓ Showing the last test turn · hide</button>}
        {canvas.nodes.length === 0 && !listMode && <div className="canvas-empty">Drag a <b>State</b> box from the left to start.</div>}
      </section>

      <aside className={`right ${panelOpen ? '' : 'closed'}`}>
        {editingView && <div className="panel-tabs">
          <button className={showEditor ? 'on' : ''} onClick={() => setTab('editor')}>⚙ {titleOf(editingView.id)}</button>
          <button className={showEditor ? '' : 'on'} onClick={openChat}>💬 Test chat</button>
        </div>}
        {showEditor && <NodeEditor node={editingView} onChange={updateNode} onClose={() => setSelected(null)} ctx={ctx} />}
        <Chat hidden={showEditor} key={project.id} project={project} variables={variables} setVariables={setVariables} titleOf={titleOf} beforeSend={beforeSend}
          onTurn={setTurn} onIssues={setIssues} onCollapse={closeChat} />
      </aside>
    </main>}

    {modal === 'new' && <NewProjectModal onCreate={createProject} onClose={() => setModal(null)} />}
    {modal === 'models' && <ModelsModal catalog={catalog} onSaved={setCatalog} onClose={() => setModal(null)} onToast={setToast} />}
    {modal === 'kbs' && project && <KnowledgeModal projectId={project.id} kbs={kbs} reload={() => reloadKbs(project.id)} models={catalog.models} onClose={() => setModal(null)} />}
  </div>
}

export default function App() {
  return <ReactFlowProvider><Studio /></ReactFlowProvider>
}
