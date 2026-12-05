import { useState } from 'react'

export default function NewProjectModal({ onCreate, onClose }) {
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
