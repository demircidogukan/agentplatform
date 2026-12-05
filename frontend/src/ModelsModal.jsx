import { useState } from 'react'
import { api } from './api.js'
import { KINDS, isDecisionsApi, kindOf } from './editors/widgets.jsx'

const TAG_IDEAS = ['fast', 'good quality', 'cheap', 'free', 'reasoning', 'multilingual']

// Free labels on a model ("fast", "good quality"…), shown wherever it is picked.
function TagEditor({ tags, onChange }) {
  const [text, setText] = useState('')
  const add = (raw) => {
    const t = raw.trim()
    if (t && !tags.some((x) => x.toLowerCase() === t.toLowerCase())) onChange([...tags, t])
    setText('')
  }
  return <div className="field"><span>Tags <small>(free text, shown when picking the model; Enter adds)</small></span>
    <div className="tag-edit">
      {tags.map((t) => <span key={t} className="tag gold">{t}<button className="x" title={`Remove ${t}`} onClick={() => onChange(tags.filter((x) => x !== t))}>×</button></span>)}
      <input aria-label="Add tag" value={text} placeholder="add a tag…" onChange={(e) => setText(e.target.value)} onBlur={() => add(text)}
        onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ',') { e.preventDefault(); add(text) } }} />
    </div>
    <div className="tag-ideas">{TAG_IDEAS.filter((t) => !tags.includes(t)).map((t) => <button key={t} className="link subtle" onClick={() => add(t)}>+ {t}</button>)}</div>
  </div>
}

// The studio's one model list. Every project picks from it: Agent (conversation, decision, background
// and embedding models), LLM call, Router, knowledge bases and the tester. Keys are stored on the
// server, per model, and never come back.
export default function ModelsModal({ catalog, onSaved, onClose, onToast }) {
  const [models, setModels] = useState(() => structuredClone(catalog.models))
  const [drafts, setDrafts] = useState({})
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const keys = catalog.keys || {}
  const changed = JSON.stringify(models) !== JSON.stringify(catalog.models)
  const setModel = (i, patch) => setModels((ms) => ms.map((m, k) => (k === i ? { ...m, ...patch } : m)))

  async function save() {
    setBusy(true); setErr('')
    try {
      const saved = await api.saveModels(models)
      onSaved(saved); setModels(structuredClone(saved.models))  // the server fills in defaults
      onToast('Models saved. Flows are rebuilt with them on the next message.')
    }
    catch (e) { setErr(e.message) }
    setBusy(false)
  }
  async function saveKey(id, value) {
    try {
      onSaved(await api.setModelKeys({ [id]: value || null }))
      setDrafts((d) => ({ ...d, [id]: '' }))
      onToast(value ? 'Key saved.' : 'Key removed.')
    } catch (e) { onToast(`Could not save the key: ${e.message}`) }
  }
  const add = (kind) => {
    const { model } = KINDS.find((k) => k.id === kind)
    // Internal only, never shown. Time-based so a removed model's number (and its stored key) isn't reused.
    const id = String(Date.now())
    setModels([...models, { id, kind, tags: [], provider: 'openrouter', model }])
  }

  return <div className="modal-bg" onClick={onClose}>
    <div className="modal models" onClick={(e) => e.stopPropagation()}>
      <div className="modal-h"><b>⚙ Models</b><button className="x big" onClick={onClose}>×</button></div>
      <div className="modal-b models-b">
        <div className="hint-box">One list for every project. Add each model under what it is for, tag it (fast, good quality…);
          you then pick it in the <b>Agent</b> box, <b>LLM call</b>, <b>Router</b>, knowledge bases and Tests.
          OpenRouter models use the server’s <code>OPENROUTER_API_KEY</code>{catalog.server_key ? ' (set)' : ' (not set)'} unless you give one here.
          OpenAI-compatible servers (vLLM, Ollama, Azure…) need a base URL.</div>

        {KINDS.map((kind) => <section key={kind.id}>
          <div className="kind-h">
            <div><div className="section-h">{kind.title}s</div><div className="tiny">{kind.help}</div></div>
            <button onClick={() => add(kind.id)}>+ {kind.title}</button>
          </div>
          {models.map((m, i) => kindOf(m) === kind && <div key={i} className="role-card">
          <div className="row between">
            <b>{m.model} <span className="tag">{kind.badge}</span></b>
            <button className="x" title="Remove" onClick={() => setModels(models.filter((_, k) => k !== i))}>×</button>
          </div>
          <div className="role-grid">
            <label className="field"><span>Model</span><input className="mono" value={m.model} placeholder="anthropic/claude-haiku-5.5" onChange={(e) => setModel(i, { model: e.target.value })} /></label>
            <label className="field"><span>Used as</span>
              <select value={m.kind || 'chat'} onChange={(e) => setModel(i, { kind: e.target.value })}>
                {KINDS.map((k) => <option key={k.id} value={k.id}>{k.title}</option>)}
              </select></label>
            <label className="field"><span>Provider</span>
              <select value={m.provider || 'openrouter'} onChange={(e) => setModel(i, { provider: e.target.value })}>
                <option value="openrouter">OpenRouter</option><option value="openai_compatible">OpenAI-compatible</option>
              </select></label>
            {m.provider === 'openai_compatible' && <label className="field"><span>Base URL</span>
              <input className={m.base_url ? '' : 'missing'} value={m.base_url || ''} placeholder="http://localhost:8000/v1" onChange={(e) => setModel(i, { base_url: e.target.value || null })} /></label>}
            {m.kind !== 'embedding' && !isDecisionsApi(m) && <>
              <label className="field"><span>Reasoning</span>
                <select value={m.reasoning || ''} onChange={(e) => setModel(i, { reasoning: e.target.value || null })}>
                  <option value="">model default</option>{['off', 'low', 'medium', 'high'].map((x) => <option key={x}>{x}</option>)}
                </select></label>
              <label className="field"><span>Temperature</span>
                <input type="number" step="0.1" min="0" max="2" value={m.temperature ?? ''} placeholder="default" onChange={(e) => setModel(i, { temperature: e.target.value === '' ? null : Number(e.target.value) })} /></label>
            </>}
            <label className="field"><span>API key {keys[m.id] ? <i className="ok-dot">● saved</i> : m.provider === 'openrouter' ? <i className="muted">server key</i> : null}</span>
              <div className="row">
                <input type="password" autoComplete="new-password" value={drafts[m.id] || ''} placeholder={keys[m.id] ? '••••••• (replace)' : 'paste a key'} onChange={(e) => setDrafts((d) => ({ ...d, [m.id]: e.target.value }))} />
                <button disabled={!drafts[m.id] || changed} title={changed ? 'Save the list first' : ''} onClick={() => saveKey(m.id, drafts[m.id])}>Save</button>
                {keys[m.id] && <button className="danger" onClick={() => saveKey(m.id, null)}>×</button>}
              </div></label>
          </div>
          <TagEditor tags={m.tags || []} onChange={(tags) => setModel(i, { tags })} />
          {isDecisionsApi(m) && <div className="tiny">Decision-only model (OpenRouter Decisions): usable for “which instructions apply” and the AI router.</div>}
          </div>)}
          {!models.some((m) => kindOf(m) === kind) && <div className="muted tiny">None added yet.</div>}
        </section>)}
        {err && <div className="error-box">{err}</div>}
      </div>
      <div className="modal-f">
        <span className="tiny grow">{changed ? 'Unsaved changes to the list.' : 'Keys are saved right away; the list with Save.'}</span>
        <button onClick={onClose}>Close</button>
        <button className="primary" disabled={!changed || busy} onClick={save}>{busy ? 'Saving…' : 'Save list'}</button>
      </div>
    </div>
  </div>
}
