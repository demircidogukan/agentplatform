// Thin client for the FastAPI backend (see backend/app/main.py). Vite proxies /api.

async function call(method, url, body) {
  const r = await fetch(url, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  const text = await r.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = text }
  if (!r.ok) {
    const detail = data?.detail
    const msg = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join('; ') : `${r.status} ${r.statusText}`
    const err = new Error(msg)
    err.status = r.status
    err.issues = data?.issues
    throw err
  }
  return data
}

const q = (params) => new URLSearchParams(Object.entries(params || {}).filter(([, v]) => v !== '' && v != null)).toString()

export const api = {
  projects: () => call('GET', '/api/projects'),
  project: (id) => call('GET', `/api/projects/${id}`),
  createProject: (name, interactive = true) => call('POST', '/api/projects', { name, interactive }),
  saveProject: (id, project) => call('PUT', `/api/projects/${id}`, project),
  deleteProject: (id) => call('DELETE', `/api/projects/${id}`),
  validate: (id, project) => call('POST', `/api/projects/${id}/validate`, project),
  conversation: (id, cid) => call('GET', `/api/v1/agents/${id}/conversations/${cid}`),
  publicChat: (id, body) => call('POST', `/api/v1/agents/${id}/chat`, body),

  // the shared model list
  models: () => call('GET', '/api/models'),
  saveModels: (models) => call('PUT', '/api/models', { models }),
  setModelKeys: (keys) => call('PUT', '/api/models/keys', keys),

  preview: (id, agent, body) => call('POST', `/api/projects/${id}/agents/${agent}/preview`, body),

  // knowledge bases
  kbFormat: () => call('GET', '/api/kb-format'),
  kbs: (id) => call('GET', `/api/projects/${id}/kbs`),
  createKb: (id, body) => call('POST', `/api/projects/${id}/kbs`, body),
  updateKb: (id, kb, body) => call('PATCH', `/api/projects/${id}/kbs/${kb}`, body),
  deleteKb: (id, kb) => call('DELETE', `/api/projects/${id}/kbs/${kb}`),
  importKb: (id, kb, body) => call('POST', `/api/projects/${id}/kbs/${kb}/import`, body),
  kbRecords: (id, kb) => call('GET', `/api/projects/${id}/kbs/${kb}/records?limit=50`),
  searchKb: (id, kb, body) => call('POST', `/api/projects/${id}/kbs/${kb}/search`, body),

  // tools
  mcpTools: (server) => call('POST', '/api/mcp/tools', server),
  tryPython: (body) => call('POST', '/api/tools/python/try', body),

  // API page, request log
  apiInfo: (id) => call('GET', `/api/projects/${id}/api-info`),
  toolApi: (id) => call('GET', `/api/projects/${id}/tool-api`),
  requests: (id, params) => call('GET', `/api/projects/${id}/requests?${q(params)}`),
  conversationLog: (id, cid) => call('GET', `/api/projects/${id}/conversations/${cid}`),

  // scenario tests
  tests: (id) => call('GET', `/api/projects/${id}/tests`),
  saveTests: (id, body) => call('PUT', `/api/projects/${id}/tests`, body),
  runTests: (id, scenario_ids) => call('POST', `/api/projects/${id}/tests/run`, { scenario_ids }),
  testRuns: (id) => call('GET', `/api/projects/${id}/tests/runs`),
  testRun: (id, run) => call('GET', `/api/projects/${id}/tests/runs/${run}`),
}

// POST /chat with stream: true, calling onEvent for every Server-Sent Event.
// Returns when the stream ends; abort with the signal.
export async function streamChat(projectId, body, onEvent, signal) {
  const r = await fetch(`/api/v1/agents/${projectId}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Source': 'studio' },
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  })
  if (!r.ok || !r.body) {
    let msg = `${r.status} ${r.statusText}`
    try { msg = (await r.json()).detail || msg } catch { /* not JSON */ }
    onEvent({ type: 'error', message: msg })
    return
  }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += value
    let cut
    while ((cut = buf.indexOf('\n\n')) >= 0) {
      const block = buf.slice(0, cut)
      buf = buf.slice(cut + 2)
      const data = block.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trimStart()).join('\n')
      if (data) {
        try { onEvent(JSON.parse(data)) } catch { /* ignore a broken event */ }
      }
    }
  }
}
