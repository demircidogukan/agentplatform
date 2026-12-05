// Shared pieces for showing a recorded turn (Requests page, test results).

export const show = (v) => (v === '' || v == null ? '—' : typeof v === 'string' ? v : JSON.stringify(v))
export const when = (ts) => new Date(ts * 1000).toLocaleString()
export const ms = (n) => (n == null ? '' : n < 1000 ? `${n} ms` : `${(n / 1000).toFixed(1)} s`)

export function ToolCalls({ calls }) {
  return (calls || []).map((tc, i) => <details key={i} className="toolcall">
    <summary>
      <span className="tc-name">🛠️ {tc.tool}</span>
      {Object.entries(tc.arguments || {}).map(([k, v]) => <span key={k} className="tc-arg">{k}: {show(v)}</span>)}
      {tc.ms != null && <span className="tc-res">{ms(tc.ms)}</span>}
    </summary>
    <pre>{typeof tc.result === 'string' ? pretty(tc.result) : JSON.stringify(tc.result, null, 2)}</pre>
  </details>)
}

function pretty(text) {
  try { return JSON.stringify(JSON.parse(text), null, 2) } catch { return text }
}

export function StateChanges({ changes }) {
  if (!changes?.length) return null
  return <div className="statechange">
    <span className="sc-l">Variables</span>
    {changes.map((x) => <span key={x.key} className="sc"><b>{x.key}</b> {show(x.from)} → <b>{show(x.to)}</b></span>)}
  </div>
}

// Box timings of one turn as bars.
export function StepBars({ steps, titleOf = (id) => id }) {
  if (!steps?.length) return null
  const max = Math.max(1, ...steps.map((s) => s.ms || 0))
  return <div className="steps-list">
    {steps.map((s) => <div key={s.node} className="tstep">
      <span className="st-n">{titleOf(s.node)}{s.status === 'waiting' && <small className="muted"> waits for the user</small>}{s.error && <small className="warn"> {s.error}</small>}</span>
      <span className="st-bar"><i style={{ left: 0, width: `${((s.ms || 0) / max) * 100}%`, background: s.status === 'error' ? 'var(--err)' : 'var(--brand)' }} /></span>
      <span className="st-d">{s.ms != null ? ms(s.ms) : '…'}</span>
    </div>)}
  </div>
}

// One request of a conversation: what the customer said, which instructions the engine
// applied and why, knowledge searches, tool calls, variable changes, the reply and timings.
export function TurnCard({ turn, index, highlight }) {
  const d = turn.detail || {}
  const steps = d.steps || []
  return <div className={`turn ${highlight ? 'hl' : ''} ${turn.status === 'error' ? 'bad' : ''}`} id={`turn-${turn.id}`}>
    <div className="turn-h">
      <b>#{index + 1}</b>
      <span className="muted">{when(turn.ts)}</span>
      <span className="tag mono" title="trace id">{turn.trace_id}</span>
      <span className="grow" />
      <span className="muted">{ms(turn.duration_ms)}</span>
      <span className={`res ${turn.status === 'ok' ? 'pass' : 'error'}`}>{turn.status === 'ok' ? '200' : turn.http_status}</span>
    </div>
    <div className="turn-b">
      {turn.message ? <div className="msg me">{turn.message}</div> : <div className="muted small">(conversation start: the flow speaks first)</div>}
      {d.rules?.length > 0 && <div className="rules-used">
        <span className="sc-l">Instructions applied</span>
        {d.rules.map((r) => <span key={r.node_id} className="rule-chip" title={r.why}>📋 {r.title}</span>)}
      </div>}
      {d.knowledge?.length > 0 && <div className="rules-used">
        <span className="sc-l">Knowledge</span>
        {d.knowledge.map((k, i) => <span key={i} className="rule-chip" title={k.query}>📚 {k.kb}: {k.results} found</span>)}
      </div>}
      <ToolCalls calls={d.tool_calls} />
      <StateChanges changes={d.state_changes} />
      {(d.messages || []).map((m, i) => <div key={i} className="msg ai">{m}</div>)}
      {d.waiting && <div className="muted small">✋ Waiting for the user’s answer ({d.waiting})</div>}
      {turn.error && <div className="error-box">{turn.error}</div>}
      {steps.length > 0 && <details className="steps"><summary><b>{ms(turn.duration_ms)}</b> · {steps.map((s) => s.node).join(' → ')}</summary><StepBars steps={steps} /></details>}
      {d.rules?.some((r) => r.why) && <details className="steps"><summary>Why these instructions</summary>
        <div className="steps-list">{d.rules.map((r) => <div key={r.node_id}><b>{r.title}</b>: {r.why || '—'}</div>)}</div>
      </details>}
      <details className="steps"><summary>Raw request / response</summary>
        <pre className="raw">{JSON.stringify({ request: d.request, messages: d.messages, tool_calls: d.tool_calls, state: d.state, events: d.events }, null, 2)}</pre>
      </details>
    </div>
  </div>
}
