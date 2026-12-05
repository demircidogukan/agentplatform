import { useRef } from 'react'

const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : '—')

// The start page: every project as a row. Open, export and delete are per row; import adds a new project.
export default function ProjectList({ projects, onOpen, onNew, onImport, onExport, onDelete }) {
  const fileInput = useRef(null)
  return <div className="page projects">
    <div className="projects-h">
      <h2>Projects</h2>
      <div className="row">
        <button className="io-btn" onClick={() => fileInput.current.click()} title="Create a project from a JSON file">⬆<span className="io-label"> Import</span></button>
        <button className="primary" onClick={onNew}>+ New project</button>
        <input ref={fileInput} type="file" accept=".json,application/json" hidden
          onChange={(e) => { const f = e.target.files[0]; e.target.value = ''; if (f) onImport(f) }} />
      </div>
    </div>
    {projects.length === 0
      ? <div className="empty-row">No projects yet. Create one, or import a JSON file.</div>
      : <table className="proj-table">
        <thead><tr><th>Name</th><th>Updated</th><th /></tr></thead>
        <tbody>
          {projects.map((p) => <tr key={p.id} onClick={() => onOpen(p.id)}>
            <td><b>{p.name}</b>{p.description && <small className="muted">{p.description}</small>}</td>
            <td className="nowrap">{when(p.updated_at)}</td>
            <td className="row-actions" onClick={(e) => e.stopPropagation()}>
              <button className="io-btn" onClick={() => onExport(p.id)} title="Download as JSON (API keys are not included)">⬇<span className="io-label"> Export</span></button>
              <button className="io-btn danger" onClick={() => onDelete(p.id, p.name)} title="Delete this project">🗑<span className="io-label"> Delete</span></button>
            </td>
          </tr>)}
        </tbody>
      </table>}
  </div>
}
