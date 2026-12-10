import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Background, ControlButton, Controls, ReactFlow, ReactFlowProvider,
  useReactFlow,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import './base.css'
import './app.css'
import './pages.css'
import { api } from './api.js'
import { ALL_DEFS, AGENT_DEFS, FLOW_DEFS, SPEAKING, edgeTypes, nodeTypes } from './nodes/index.js'
import NodeEditor from './editors/NodeEditor.jsx'
import AgentBuilder from './AgentBuilder.jsx'
import PromptPreview from './PromptPreview.jsx'
import Chat from './Chat.jsx'
import ModelsModal from './ModelsModal.jsx'
import KnowledgeModal from './KnowledgeModal.jsx'
import Tests from './Tests.jsx'
import ProjectList from './ProjectList.jsx'
import ProjectSwitcher from './ProjectSwitcher.jsx'
import { layout, flowLayout } from './layout.js'
import { EXIT, SECTIONS, USER_MESSAGE, variablesOf, outputsOf, toolView } from './logic.js'
import { EMPTY, canvasOf, dropDeadRouteEdges, toSaved, withLayout } from './studio/document.js'
import NewProjectModal from './studio/NewProjectModal.jsx'
import { useCanvasEditing } from './studio/useCanvasEditing.js'
import { useCanvasView } from './studio/useCanvasView.js'
import { useHistory } from './studio/useHistory.js'
import { exportProject, importProject } from './studio/files.js'

const VIEWS = [
  { id: 'flow', ico: '🧩', label: 'Flow' },
  { id: 'tests', ico: '🧪', label: 'Tests' },
]
// Same bar as the views, but these open a dialog over the current view.
const DIALOGS = [
  { id: 'kbs', ico: '📚', label: 'Knowledge', title: 'Knowledge bases of this project' },
  { id: 'models', ico: '⚙️', label: 'Models', title: 'The model list every project picks from' },
]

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
  // Which part of an Agent box was clicked (Select / Think / Reply): its editor shows only that part.
  const [agentFocus, setAgentFocus] = useState(null)
  useEffect(() => { setTab('editor') }, [selected, agentFocus])
  const [fitPending, setFitPending] = useState(false)
  const [view, setView] = useState('flow')        // flow | tests
  const [catalog, setCatalog] = useState({ models: [], keys: {} })  // the studio's model list
  const [kbs, setKbs] = useState([])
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
    setProject(p); setLevel(null); setSelected(null); setDirty(flow !== saved.flow); setTurn(null); setOnList(false)
    reloadKbs(id)
    api.validate(id).then((r) => setIssues(r.issues)).catch(() => setIssues([]))
    setFitPending(true)
  }
  // Esc closes the box editor (a modal on top keeps it).
  useEffect(() => {
    if (!selected || modal) return
    // An open drop-down takes Esc for itself first.
    const close = (e) => { if (e.key === 'Escape' && !e.target.closest?.('[aria-expanded="true"]')) setSelected(null) }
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
  const interactive = project?.interactive !== false
  const history = useHistory(project, setProject, setDirty)
  const markDirty = history.markDirty
  const { edit, onNodesChange, onEdgesChange, isValidConnection, onConnect, onDrop, updateNode, setEdgeKind } =
    useCanvasEditing({ canvas, level, selected, setSelected, setProject, setDirty: markDirty, interactive, flow })

  // Ctrl+Z undoes, Ctrl+Shift+Z / Ctrl+Y redoes. Inside a text field the browser's own undo runs.
  useEffect(() => {
    if (!project || onList || view !== 'flow' || modal) return
    const onKey = (e) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return
      const key = e.key.toLowerCase()
      if (key !== 'z' && key !== 'y') return
      if (e.target.closest?.('input, textarea, select, [contenteditable="true"]')) return
      e.preventDefault()
      const f = key === 'y' || e.shiftKey ? history.redo() : history.undo()
      if (!f) return
      // The open agent or the selected box may be gone in the flow we stepped to.
      const lv = level && f.nodes.some((n) => n.id === level) ? level : null
      if (lv !== level) setLevel(null)
      if (selected && !canvasOf({ flow: f }, lv).nodes.some((n) => n.id === selected)) setSelected(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [project, onList, view, modal, history, level, selected])

  // part: which arm of the agent opens first ('prompt' or 'tools'), from the slice that was clicked.
  // null = the whole agent (prompt and tools); 'prompt' or 'tools' = only that one.
  const [agentPart, setAgentPart] = useState(null)
  const openCanvas = useCallback((id, part = null) => { setAgentPart(part); setLevel(id); setSelected(null); setFitPending(true) }, [])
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
    setProject(null); setDirty(false); setLevel(null); setSelected(null); setTurn(null); setOnList(true)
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


  // ── what React Flow draws ──────────────────────────────────────────────────

  const variables = useMemo(() => (project ? variablesOf(project) : []), [project])
  // What templates and conditions can read: the variables and every box's output.
  const readable = useMemo(() => [USER_MESSAGE, SECTIONS, EXIT, ...variables, ...outputsOf(project)], [variables, project])
  // The state panel edits the State box's variables.
  const setVariables = useCallback((vars) => {
    setProject((p) => ({ ...p, flow: { ...p.flow, nodes: p.flow.nodes.map((n) => (n.type === 'state' ? { ...n, data: { ...n.data, variables: vars } } : n)) } }))
    markDirty(true)
  }, [])
  const kbById = useMemo(() => Object.fromEntries(kbs.map((k) => [k.id, k])), [kbs])
  const agentTurn = level ? turn?.agents?.[level] : null

  const { viewNodes, placedNodes, viewEdges } = useCanvasView({ canvas, level, issues, turn, agentTurn, openCanvas, kbById, interactive, catalog, setEdgeKind })

  // Tools already set up in other agents of this project, offered with one click.
  const toolCatalog = useMemo(() => {
    const seen = new Map()
    for (const n of project?.flow.nodes || []) if (n.type === 'agent' && n.id !== level)
      for (const t of n.data.canvas?.nodes || []) if (t.type === 'tool' && t.data.name && !seen.has(t.data.name)) seen.set(t.data.name, t)
    return [...seen.values()]
  }, [project, level])
  const flowNode = (id) => project?.flow.nodes.find((n) => n.id === id)
  const editingView = viewNodes.find((n) => n.id === selected && ALL_DEFS[n.type]?.Editor) // sections have no panel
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
    canvas: level ? canvas : null, editCanvas: level ? edit : null,
    // On the flow: its boxes and connections, so the Agent editor can set the conditions of its Select connections.
    flow: level ? null : canvas, editFlow: level ? null : edit, agentFocus, setAgentFocus }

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

    {onList || !project ? <ProjectList projects={projects} onOpen={open} onNew={() => setModal('new')} onImport={(file) => importProject(file, { reloadProjects, setToast })} onExport={(id) => exportProject(id, setToast)} onDelete={deleteProject} />
      : view === 'tests' ? <Tests projectId={project.id} dirty={dirty} onSave={save} models={catalog.models} />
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
        {listMode ? <AgentBuilder key={level} part={agentPart} onPreview={() => setModal('preview')} agent={flowNode(level)} onAgent={(patch) => updateNode(level, patch)} canvas={canvas} edit={edit} onEdit={setSelected} selected={selected}
          agentTurn={agentTurn} kbById={kbById} kbs={kbs} catalog={toolCatalog} variables={readable} issuesOf={(id) => issues.filter((i) => i.node === level && i.agent_node === id)} /> : <ReactFlow
          key={level || 'flow'}
          nodes={placedNodes} edges={viewEdges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
          onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
          onConnect={onConnect} isValidConnection={isValidConnection} connectionMode={level ? 'loose' : 'strict'}
          onNodeClick={(e, n) => {
            if (n.type === 'response') return
            const part = n.type === 'agent' && !level ? e.target.closest?.('[data-part]')?.dataset.part : null
            if (part === 'prompt' || part === 'tools') return openCanvas(n.id, part)
            setAgentFocus(part || null); setSelected(n.id)
          }} onPaneClick={() => setSelected(null)}
          deleteKeyCode={['Delete', 'Backspace']} forceColorMode="light" minZoom={0.1} fitView
        >
          <Background gap={18} />
          <Controls>
            <ControlButton onClick={history.undo} disabled={!history.canUndo} title="Undo (Ctrl+Z)">↶</ControlButton>
            <ControlButton onClick={history.redo} disabled={!history.canRedo} title="Redo (Ctrl+Y)">↷</ControlButton>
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

    {modal === 'preview' && project && level && <PromptPreview project={project} agentId={level} onClose={() => setModal(null)} />}
    {modal === 'new' && <NewProjectModal onCreate={createProject} onClose={() => setModal(null)} />}
    {modal === 'models' && <ModelsModal catalog={catalog} onSaved={setCatalog} onClose={() => setModal(null)} onToast={setToast} />}
    {modal === 'kbs' && project && <KnowledgeModal projectId={project.id} kbs={kbs} reload={() => reloadKbs(project.id)} models={catalog.models} onClose={() => setModal(null)} />}
  </div>
}

export default function App() {
  return <ReactFlowProvider><Studio /></ReactFlowProvider>
}
