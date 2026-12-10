import { useEffect, useRef, useState } from 'react'
import { api, streamChat } from './api.js'
import { USER_MESSAGE, parseDefault } from './logic.js'
import StatePanel from './StatePanel.jsx'
import TraceView from './Trace.jsx'
import { newTurn, recordEvent } from './turnRecord.js'
import SentButton from './SentView.jsx'

const show = (v) => (typeof v === 'string' ? v : JSON.stringify(v))
const short = (s, n = 160) => (s && s.length > n ? s.slice(0, n) + '…' : s)

function pretty(text) {
  try { return JSON.stringify(JSON.parse(text), null, 2) } catch { return text }
}

export default function Chat({ project, variables, setVariables, titleOf, beforeSend, onTurn, onIssues, onCollapse, hidden }) {
  const storeKey = `chat:${project.id}`
  const interactive = project.interactive !== false  // otherwise every send is a new run
  const [cid, setCid] = useState(null)
  const [items, setItems] = useState([])
  const [vars, setVars] = useState(null)        // values in the open conversation
  const [changes, setChanges] = useState({})    // variable → {from, to}, for the last turn
  const [waiting, setWaiting] = useState(null)  // "Ask the user" box waiting for the next message
  const [busy, setBusy] = useState(false)
  const [text, setText] = useState('')
  const [stateOpen, setStateOpen] = useState(() => localStorage.getItem('stateShown') === '1')  // closed until asked for
  const pinKey = `pins:${project.id}`
  const [pins, setPins] = useState(() => JSON.parse(localStorage.getItem(pinKey) || '[]'))
  const togglePin = (name) => setPins((p) => {
    const next = p.includes(name) ? p.filter((x) => x !== name) : [...p, name]
    localStorage.setItem(pinKey, JSON.stringify(next))
    return next
  })
  const abort = useRef(null)
  const scroller = useRef(null)

  // Reopen the last conversation of this project.
  useEffect(() => {
    let gone = false
    setItems([]); setVars(null); setCid(null); setChanges({}); setWaiting(null); onTurn(null)
    const saved = interactive && localStorage.getItem(storeKey)
    if (saved) {
      api.conversation(project.id, saved).then((c) => {
        if (gone) return
        setCid(saved); setVars(c.vars); setWaiting(c.waiting || null)
        setItems(c.messages.map((m) => ({ kind: m.role === 'user' ? 'user' : m.kind === 'progress' ? 'progress' : 'assistant', text: m.text, node: m.node })))
      }).catch((e) => { if (e.status === 404) localStorage.removeItem(storeKey) })
    }
    return () => { gone = true; abort.current?.abort() }
  }, [project.id])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { scroller.current?.scrollTo({ top: scroller.current.scrollHeight }) }, [items])

  function reset() {
    abort.current?.abort()
    localStorage.removeItem(storeKey)
    setCid(null); setItems([]); setVars(null); setChanges({}); setWaiting(null); onTurn(null)
  }

  async function send(message) {
    if (busy) return
    try { await beforeSend() } catch (e) { setItems((xs) => [...xs, { kind: 'error', text: e.message }]); return }
    if (!interactive) { setItems([]); setVars(null) }
    const turn = newTurn()
    const started = performance.now()
    setBusy(true); setText(''); setWaiting(null); setChanges({})
    if (message) setItems((xs) => [...xs, { kind: 'user', text: message }])
    const ctl = new AbortController()
    abort.current = ctl
    const patch = (fn) => setItems((xs) => fn([...xs]))

    const at = () => performance.now() - started
    const onEvent = (ev) => {
      recordEvent(turn, ev, at(), titleOf)  // the trace, the canvas highlights, what was sent
      switch (ev.type) {
        case 'start':
          setCid(ev.conversation_id); if (interactive) localStorage.setItem(storeKey, ev.conversation_id)
          break
        case 'node':
          onTurn({ ...turn, live: true })
          break
        case 'token':
          patch((xs) => {
            const i = xs.findIndex((x) => x.draft && x.id === ev.id)
            if (i >= 0) xs[i] = { ...xs[i], text: xs[i].text + ev.text }
            else xs.push({ kind: 'assistant', id: ev.id, node: ev.node, text: ev.text, draft: true })
            return xs
          })
          break
        case 'message':
          onTurn({ ...turn, live: true })
          patch((xs) => {
            let i = -1
            for (let k = xs.length - 1; k >= 0; k--) if (xs[k].draft && xs[k].node === ev.node) { i = k; break }
            const item = { kind: ev.kind === 'progress' ? 'progress' : 'assistant', node: ev.node, text: ev.text }
            if (i >= 0) xs[i] = item
            else xs.push(item)
            return xs
          })
          break
        case 'tool':
          if (ev.phase === 'call') {
            patch((xs) => [...xs, { kind: 'tool', id: ev.id, node: ev.node, name: ev.name, args: ev.args }])
          } else {
            patch((xs) => {
              const i = xs.findIndex((x) => x.kind === 'tool' && x.id === ev.id)
              const res = { result: ev.content, vars: ev.vars, ms: ev.ms }
              if (i >= 0) xs[i] = { ...xs[i], ...res }
              else xs.push({ kind: 'tool', id: ev.id, node: ev.node, name: ev.name, ...res })
              return xs
            })
          }
          onTurn({ ...turn, live: true })
          break
        case 'trace':
          if (ev.event !== 'sent') onTurn({ ...turn, live: true })
          break
        case 'done': {
          setVars(ev.vars)
          setWaiting(ev.waiting || null)
          setChanges(ev.var_changes || {})
          patch((xs) => {
            // Drafts a later step replaced (e.g. a suppressed progress message) disappear.
            const final = new Set(ev.messages.filter((m) => m.role === 'assistant').map((m) => m.text))
            xs = xs.filter((x) => !x.draft || final.has(x.text)).map((x) => (x.draft ? { ...x, draft: false } : x))
            const shown = new Set(xs.filter((x) => x.kind === 'assistant' || x.kind === 'progress').map((x) => x.text))
            for (const m of ev.messages) {
              if (m.role === 'assistant' && !shown.has(m.text)) xs.push({ kind: m.kind === 'progress' ? 'progress' : 'assistant', node: m.node, text: m.text })
            }
            if (ev.waiting) xs.push({ kind: 'waiting', node: ev.waiting })
            xs.push({ kind: 'turn', turn, ms: ev.ms })
            return xs
          })
          onTurn({ ...turn })
          break
        }
        case 'error':
          patch((xs) => [...xs.filter((x) => !x.draft), { kind: 'error', text: ev.message, issues: ev.issues },
            ...(turn.sent.length ? [{ kind: 'turn', turn, ms: turn.ms }] : [])])
          if (ev.issues) onIssues(ev.issues)
          break
        default:
      }
    }

    try {
      await streamChat(project.id, { conversation_id: interactive ? cid : null, message: message || null, state: null }, onEvent, ctl.signal)
    } catch (e) {
      if (e.name !== 'AbortError') setItems((xs) => [...xs, { kind: 'error', text: e.message }])
    } finally {
      setBusy(false)
      setItems((xs) => xs.map((x) => (x.draft ? { ...x, draft: false } : x)))
      if (!turn.ms) turn.ms = Math.round(performance.now() - started)
    }
  }

  const defaults = { [USER_MESSAGE.name]: '', ...Object.fromEntries(variables.map((v) => [v.name, parseDefault(v)])) }
  const current = vars || defaults
  const changed = Object.keys(changes).length

  const toggleState = (open) => { setStateOpen(open); localStorage.setItem('stateShown', open ? '1' : '0') }
  return <div className="chat" hidden={hidden}>
    <div className="chat-h">
      <div className="chat-title"><b>{interactive ? 'Test chat' : 'Test run'}</b><small>{cid ? `conversation ${cid.slice(0, 8)}` : 'Runs the saved flow'}</small></div>
      <div className="row">
        <button className={`state-btn ${stateOpen ? 'on' : ''}`} onClick={() => toggleState(!stateOpen)} title={stateOpen ? 'Hide state' : 'Show state'}>State{changed > 0 && <span className="state-count" title={`${changed} changed in the last turn`}>{changed}</span>}</button>
        <button onClick={reset} disabled={!cid && !items.length} title="Start over">↺ New</button>
        <button className="x big" onClick={onCollapse} title="Hide chat">›</button>
      </div>
    </div>

    {stateOpen && <StatePanel values={current} changes={changes} live={!!vars} variables={variables} setVariables={setVariables} pins={pins} togglePin={togglePin} onCollapse={() => toggleState(false)} titleOf={titleOf} />}

    <div className="msgs" ref={scroller}>
      {items.length === 0 && !busy && <div className="chat-empty">
        <div className="big-ico">💬</div>
        <b>Try the flow</b>
        <span>{interactive ? 'Type a message below, or open the conversation to let the flow speak first.' : 'Type an input below, or run without one. Every send is a new run.'} Edits are saved before each message.</span>
        <button className="primary" onClick={() => send(null)}>{interactive ? 'Open conversation' : 'Run without input'}</button>
      </div>}
      {items.map((x, i) => <ChatItem key={i} x={x} titleOf={titleOf} />)}
      {busy && <div className="typing"><span /><span /><span />working…</div>}
    </div>

    <form className="composer" onSubmit={(e) => { e.preventDefault(); if (text.trim()) send(text.trim()) }}>
      <input value={text} onChange={(e) => setText(e.target.value)} placeholder={busy ? 'Answering…' : waiting ? `✋ Answer for ${titleOf(waiting)}` : 'Write a message'} disabled={busy} />
      <button className="primary" disabled={busy || !text.trim()}>Send</button>
    </form>
  </div>
}

function ChatItem({ x, titleOf }) {
  switch (x.kind) {
    case 'user': return <div className="msg me">{x.text}</div>
    case 'assistant': return <div className={`msg ai ${x.draft ? 'streaming' : ''}`}>{x.node && <span className="msg-node">{titleOf(x.node)}</span>}{x.text}</div>
    case 'progress': return <div className="msg ai progress">{x.text}</div>
    case 'tool': return <details className="toolcall">
      <summary>
        <span className="tc-name">🛠 {x.name}</span>
        {Object.entries(x.args || {}).map(([k, v]) => <span key={k} className="tc-arg">{k}: {short(show(v), 40)}</span>)}
        <span className="tc-res">{x.result === undefined ? '…' : `→ ${short(x.result, 60)}`}</span>
      </summary>
      {x.result !== undefined && <pre>{pretty(x.result)}</pre>}
      {x.vars && Object.keys(x.vars).length > 0 && <div className="tiny">sets {Object.entries(x.vars).map(([k, v]) => `${k} = ${show(v)}`).join(', ')}</div>}
    </details>
    case 'waiting': return <div className="routechip">✋ {titleOf(x.node)} waits for your answer</div>
    case 'turn': return <div className="sv-turn"><SentButton sent={x.turn.sent} titleOf={titleOf} /><TraceView turn={x.turn} ms={x.ms} titleOf={titleOf} /></div>
    case 'error': return <div className="error-box">⚠ {x.text}{x.issues && <ul>{x.issues.filter((i) => i.level === 'error').slice(0, 6).map((i, k) => <li key={k}>{i.node ? `${titleOf(i.node)}: ` : ''}{i.message}</li>)}</ul>}</div>
    default: return null
  }
}
