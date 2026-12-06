import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import Markdown from './Markdown.jsx'

// What the agent's model was sent during one test-chat turn: one entry per model call
// (a tool step makes a new call), straight from the backend's "sent" events.

const ROLE = { human: 'User', ai: 'Agent', tool: 'Tool result', system: 'System' }
const asText = (v) => (typeof v === 'string' ? v : JSON.stringify(v, null, 2))

function Dialog({ sent, titleOf, onClose }) {
  const [at, setAt] = useState(sent.length - 1)
  const [raw, setRaw] = useState(false)
  const call = sent[at]
  const exact = JSON.stringify({ system: call.system, messages: call.messages, tools: call.tools }, null, 2)
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return <div className="modal-bg" onClick={onClose}>
    <div className="modal preview" onClick={(e) => e.stopPropagation()}>
      <div className="modal-h"><b>📤 Sent to the agent’s model</b><button className="x big" onClick={onClose}>×</button></div>
      <div className="modal-b sv">
        <div className="row between wrap">
          <div className="row wrap">{sent.length > 1 && <div className="seg">{sent.map((c, i) => <button key={i} className={i === at ? 'on' : ''} onClick={() => setAt(i)}>Call {i + 1} · {titleOf(c.node)}</button>)}</div>}</div>
          <div className="row">
            <div className="seg"><button className={raw ? '' : 'on'} onClick={() => setRaw(false)}>Readable</button><button className={raw ? 'on' : ''} onClick={() => setRaw(true)}>Raw</button></div>
            <button className="small" onClick={() => navigator.clipboard.writeText(raw ? exact : call.system.join('\n\n'))}>{raw ? 'Copy all' : 'Copy prompt'}</button>
          </div>
        </div>
        {raw ? <pre className="pv-raw">{exact}</pre> : <>
          {call.system.map((part, i) => <div key={i} className="pv-part">
            <div className="pv-part-h">{i === 0 ? 'System prompt' : 'Added for this step'}</div>
            <Markdown text={part} titleOf={titleOf} />
          </div>)}
          <div className="pv-part">
            <div className="pv-part-h">Conversation ({call.messages.length} message{call.messages.length === 1 ? '' : 's'})</div>
            <div className="sv-msgs">{call.messages.map((m, i) => <div key={i} className={`sv-msg ${m.role}`}>
              <b>{ROLE[m.role] || m.role}{m.name ? ` · ${m.name}` : ''}</b>
              {asText(m.content) && <div>{asText(m.content)}</div>}
              {m.tool_calls?.map((c, k) => <div key={k} className="sv-call">🛠️ {c.name}({JSON.stringify(c.args)})</div>)}
            </div>)}</div>
          </div>
          <div className="pv-part">
            <div className="pv-part-h">Tools offered ({call.tools.length})</div>
            <div className="sv-msgs">{call.tools.length === 0 && <div className="muted">None</div>}
              {call.tools.map((t, i) => <details key={i}><summary><b>{t.function?.name || t.name}</b> <span className="muted">{t.function?.description || t.description}</span></summary>
                <pre className="pv-raw">{JSON.stringify(t, null, 2)}</pre></details>)}</div>
          </div>
        </>}
      </div>
    </div>
  </div>
}

export default function SentButton({ sent, titleOf }) {
  const [open, setOpen] = useState(false)
  if (!sent?.length) return null
  return <>
    <button className="sv-open" onClick={() => setOpen(true)} title="The exact prompt, messages and tools the model got">📤 What was sent{sent.length > 1 ? ` (${sent.length} calls)` : ''}</button>
    {open && createPortal(<Dialog sent={sent} titleOf={titleOf} onClose={() => setOpen(false)} />, document.body)}
  </>
}
