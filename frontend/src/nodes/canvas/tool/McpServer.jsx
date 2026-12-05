import { useEffect, useRef, useState } from 'react'
import { api } from '../../../api.js'
import { slug } from '../../../logic.js'
import { Field, Pairs } from '../../../editors/widgets.jsx'

export default function McpServerSection({ d, set }) {
  const sv = d.server || {}
  const setS = (patch) => set({ server: { ...sv, ...patch } })
  const stdio = sv.transport === 'stdio'
  const [tools, setTools] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const latest = useRef(0) // answers of an earlier server setting are dropped
  async function load() {
    const call = ++latest.current
    setBusy(true); setErr('')
    try {
      const found = (await api.mcpTools(sv)).tools
      if (call === latest.current) setTools(found)
    } catch (e) {
      if (call === latest.current) { setErr(e.message); setTools(null) }
    }
    if (call === latest.current) setBusy(false)
  }
  // A URL is listed by itself; a local command only runs when asked to.
  const address = JSON.stringify(sv)
  useEffect(() => {
    latest.current++
    setTools(null); setErr(''); setBusy(false)
    if (stdio || !/^https?:\/\/\S+/.test(sv.url || '')) return
    const timer = setTimeout(load, 500)
    return () => clearTimeout(timer)
  }, [address])
  function pick(t) {
    // Name and description follow the tool unless they were written by hand.
    const prev = tools.find((x) => x.name === d.mcp_tool)
    const ownName = d.name && d.name !== 'new_tool' && d.name !== slug(d.mcp_tool || '', 'tool')
    const ownText = d.description && d.description !== prev?.description
    set({ mcp_tool: t.name, name: ownName ? d.name : slug(t.name, 'tool'), description: ownText ? d.description : t.description, parameters: t.parameters })
  }
  const missing = tools && d.mcp_tool && !tools.some((t) => t.name === d.mcp_tool)
  return <>
    <div className="step"><span>1</span>MCP server</div>
    <div className="seg" style={{ marginBottom: 8 }}>
      {[['http', 'Streamable HTTP'], ['sse', 'SSE'], ['stdio', 'Local command']].map(([k, l]) => <button key={k} className={(sv.transport || 'http') === k ? 'on' : ''} onClick={() => setS({ transport: k })}>{l}</button>)}
    </div>
    {stdio ? <>
      <Field label="Command" hint="Started by the backend, e.g. npx or uvx."><input className="mono" value={sv.command || ''} placeholder="npx" onChange={(e) => setS({ command: e.target.value })} /></Field>
      <Field label="Arguments" hint="One per line."><textarea className="mono" rows={2} value={(sv.args || []).join('\n')} placeholder="-y&#10;@modelcontextprotocol/server-everything" onChange={(e) => setS({ args: e.target.value.split('\n').filter((x) => x !== '') })} /></Field>
      <Field label="Environment"><Pairs items={sv.env} onChange={(env) => setS({ env })} addLabel="Add variable" namePh="API_KEY" /></Field>
    </> : <>
      <Field label="URL"><input className={`mono ${sv.url ? '' : 'missing'}`} value={sv.url || ''} placeholder="http://localhost:3001/mcp" onChange={(e) => setS({ url: e.target.value })} /></Field>
      <Field label="Headers"><Pairs items={sv.headers} onChange={(headers) => setS({ headers })} addLabel="Add header" namePh="Authorization" /></Field>
    </>}

    <div className="mcp-h">
      <b>Tool to call</b>
      <span className="muted">{busy ? 'Connecting…' : tools ? `${tools.length} on this server` : ''}</span>
      <button className="link" disabled={busy} onClick={load}>⟳ {tools ? 'Refresh' : 'Load tools'}</button>
    </div>
    {err && <div className="error-box">{err}</div>}
    {missing && <div className="error-box">The server has no tool called <code>{d.mcp_tool}</code>. Pick another one.</div>}
    <div className="mcp-tools" role="radiogroup" aria-label="Tool to call">
      {tools ? tools.map((t) => {
        const on = t.name === d.mcp_tool
        return <button key={t.name} type="button" role="radio" aria-checked={on} className={`mcp-tool ${on ? 'on' : ''}`} onClick={() => { if (!on) pick(t) }}>
          <span className="dot" />
          <span className="grow">
            <code>{t.name}</code>
            {t.description && <small>{t.description}</small>}
            <small>{t.parameters.length ? `Inputs: ${t.parameters.map((p) => p.name).join(', ')}` : 'No inputs'}</small>
          </span>
          {on && <em>Selected</em>}
        </button>
      }) : d.mcp_tool ? <div className="mcp-tool on">
        <span className="dot" />
        <span className="grow"><code>{d.mcp_tool}</code><small>Load the tools to see the others.</small></span>
        <em>Selected</em>
      </div> : <div className="tiny">No tool picked yet.</div>}
    </div>
  </>
}
