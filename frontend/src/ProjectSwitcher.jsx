import { useEffect, useRef, useState } from 'react'

const GridIcon = () => <svg viewBox="0 0 24 24" aria-hidden="true">
  <rect x="3.5" y="3.5" width="7" height="7" rx="2" /><rect x="13.5" y="3.5" width="7" height="7" rx="2" />
  <rect x="3.5" y="13.5" width="7" height="7" rx="2" /><rect x="13.5" y="13.5" width="7" height="7" rx="2" />
</svg>

const initial = (name) => (name.trim()[0] || '?').toUpperCase()

// The header breadcrumb: "Projects / <name>". The name opens a searchable list to jump between projects.
export default function ProjectSwitcher({ projects, project, onOpen, onAll, onNew }) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [at, setAt] = useState(0)  // row picked by the arrow keys
  const root = useRef(null)
  const trigger = useRef(null)
  const list = useRef(null)
  const found = projects.filter((p) => p.name.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()))

  useEffect(() => {
    if (!open) return
    const outside = (e) => { if (!root.current.contains(e.target)) setOpen(false) }
    document.addEventListener('pointerdown', outside, true)
    return () => document.removeEventListener('pointerdown', outside, true)
  }, [open])
  useEffect(() => { list.current?.children[at]?.scrollIntoView({ block: 'nearest' }) }, [at, open])

  const toggle = () => {
    setQuery(''); setAt(Math.max(0, projects.findIndex((p) => p.id === project.id))); setOpen(!open)
  }
  const close = () => { setOpen(false); trigger.current.focus() }
  const pick = (id) => { close(); if (id !== project.id) onOpen(id) }
  const onKeyDown = (e) => {
    if (e.key === 'Escape') { e.stopPropagation(); close() }
    else if (e.key === 'ArrowDown') { e.preventDefault(); setAt(Math.min(at + 1, found.length - 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setAt(Math.max(at - 1, 0)) }
    else if (e.key === 'Enter' && e.target.tagName === 'INPUT') { e.preventDefault(); if (found[at]) pick(found[at].id) }
  }

  return <nav className="switcher" aria-label="Project">
    <button className="sw-all" onClick={onAll} title="All projects"><GridIcon /><span>Projects</span></button>
    <i className="sw-slash">/</i>
    <div className="sw" ref={root} onKeyDown={open ? onKeyDown : undefined}
      onBlur={(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}>
      <button ref={trigger} className={`sw-current ${open ? 'on' : ''}`} onClick={toggle} aria-expanded={open} title="Switch project">
        <span className="sw-avatar">{initial(project.name)}</span>
        <span className="sw-name">{project.name}</span>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m8 9 4-4 4 4M8 15l4 4 4-4" /></svg>
      </button>
      {open && <div className="sw-pop">
        <input autoFocus value={query} placeholder="Find a project…" aria-label="Find a project"
          onChange={(e) => { setQuery(e.target.value); setAt(0) }} />
        <div className="sw-list" ref={list}>
          {found.map((p, i) => <button key={p.id} className={i === at ? 'at' : ''} onClick={() => pick(p.id)} onMouseMove={() => setAt(i)}>
            <span className="sw-avatar">{initial(p.name)}</span>
            <span className="sw-name">{p.name}</span>
            {p.id === project.id && <svg viewBox="0 0 24 24" aria-label="Open now"><path d="m5 12.5 4.5 4.5L19 7.5" /></svg>}
          </button>)}
          {found.length === 0 && <div className="sw-none">No project matches.</div>}
        </div>
        <div className="sw-foot">
          <button onClick={() => { close(); onNew() }}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>New project</button>
          <button onClick={() => { close(); onAll() }}><GridIcon />All projects</button>
        </div>
      </div>}
    </div>
  </nav>
}
