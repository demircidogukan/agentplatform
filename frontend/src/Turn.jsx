// Shared pieces for showing a recorded turn (test results).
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
