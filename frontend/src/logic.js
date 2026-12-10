// Condition rows ↔ the Jinja the backend evaluates (app/templating.py).
// A row is {left, op, value}; left is "state.x", "args.p".

export const OPS = {
  eq: { label: 'is', sym: '=' },
  neq: { label: 'is not', sym: '≠' },
  gt: { label: '>', sym: '>' },
  gte: { label: '≥', sym: '≥' },
  lt: { label: '<', sym: '<' },
  lte: { label: '≤', sym: '≤' },
  contains: { label: 'contains', sym: 'contains' },
  in: { label: 'is one of', sym: 'in' },
  empty: { label: 'is empty', sym: 'is empty', unary: true },
  filled: { label: 'is filled', sym: 'is filled', unary: true },
  true: { label: 'is true', sym: 'is true', unary: true },
  false: { label: 'is false', sym: 'is false', unary: true },
}

const NUMERIC = new Set(['number', 'integer'])

// A literal for the right-hand side, typed like the left-hand field.
function literal(raw, kind) {
  const s = String(raw ?? '').trim()
  if (s.startsWith('{{') && s.endsWith('}}')) return s.slice(2, -2).trim()   // an expression typed by hand
  if (/^(state|args)(\.\w+)+$/.test(s)) return s                               // another field
  if (NUMERIC.has(kind) && s !== '' && !Number.isNaN(Number(s))) return String(Number(s))
  if (kind === 'boolean') return ['true', '1', 'yes', 'evet'].includes(s.toLowerCase()) ? 'true' : 'false'
  return JSON.stringify(s)
}

export function compileRow(row, kind) {
  const { left, op } = row
  if (!left) return ''
  const v = row.value
  switch (op) {
    case 'eq': return `${left} == ${literal(v, kind)}`
    case 'neq': return `${left} != ${literal(v, kind)}`
    case 'gt': return `${left} > ${literal(v, 'number')}`
    case 'gte': return `${left} >= ${literal(v, 'number')}`
    case 'lt': return `${left} < ${literal(v, 'number')}`
    case 'lte': return `${left} <= ${literal(v, 'number')}`
    case 'contains': return `${JSON.stringify(String(v ?? '').toLowerCase())} in (${left} | string | lower)`
    case 'in': return `${left} in [${String(v ?? '').split(',').map((x) => x.trim()).filter(Boolean).map((x) => literal(x, kind)).join(', ')}]`
    case 'empty': return `not ${left}`
    case 'filled': return `${left} is defined and ${left} not in (none, '')`
    case 'true': return `${left} == true`
    case 'false': return `${left} != true`
    default: return ''
  }
}

// rows + "all"/"any" → one Jinja boolean. Empty → "".
export function compileRows(rows, match, kinds) {
  const parts = (rows || []).map((r) => compileRow(r, kinds[r.left])).filter(Boolean)
  if (!parts.length) return ''
  if (parts.length === 1) return parts[0]
  return parts.map((p) => `(${p})`).join(match === 'any' ? ' or ' : ' and ')
}

export function describeRow(r) {
  const op = OPS[r.op] || { sym: r.op }
  const left = (r.left || '?').replace(/^state\./, '').replace(/^args\./, 'input ')
  return op.unary ? `${left} ${op.sym}` : `${left} ${op.sym} ${r.value ?? ''}`
}

export function describeRows(rows, match) {
  return (rows || []).filter((r) => r.left).map(describeRow).join(match === 'any' ? ' or ' : ' and ')
}

// A Jinja check in words: state.card_status == 'blocked' -> card_status is blocked
function plain(expr) {
  if (!expr?.trim()) return ''
  return expr.trim().replace(/\bstate\./g, '').replace(/\s*==\s*/g, ' is ').replace(/\s*!=\s*/g, ' is not ')
    .replace(/\s*>=\s*/g, ' is at least ').replace(/\s*<=\s*/g, ' is at most ').replace(/\s*>\s*/g, ' is more than ').replace(/\s*<\s*/g, ' is less than ')
    .replace(/\bnot\s+(\w+)/g, '$1 is empty').replace(/['"]/g, '')
}
export const condText = (c) => {
  if (c.data.mode === 'mention') return c.data.words?.length ? `mentions ${c.data.words.join(' / ')}` : ''
  if (c.data.mode === 'ai') return c.data.condition?.trim() ? `AI thinks: ${c.data.condition.trim()}` : ''
  if (c.data.mode === 'similarity') {
    const first = (c.data.examples || []).find((s) => s.trim())
    return first ? `similar to: ${first.trim()}` : ''
  }
  return describeRows(c.data.conditions, c.data.match) || plain(c.data.expression)
}

// What each flow box saves when it runs, readable as state.<name>
// (mirrors the box outputs of backend/app/compiler/build.py).
export const outputName = (id) => (/^[A-Za-z_]\w*$/.test(id) ? `nodes.${id}` : `nodes['${id}']`)

export function outputsOf(project) {
  return (project?.flow?.nodes || []).filter((n) => n.type !== 'response').flatMap((n) => {
    const d = n.data || {}
    const title = d.title || n.id
    const base = outputName(n.id)
    const part = (key, type) => ({ name: `${base}.${key}`, label: `${title} › ${key}`, type, description: 'box output' })
    const parts = n.type === 'llm' && d.output === 'json' ? (d.fields || []).filter((f) => f.name).map((f) => part(f.name, f.type))
      : n.type === 'router' ? [part('route', 'string'), part('label', 'string')]
        : n.type === 'set_state' ? [...new Set((d.updates || []).map((u) => u.variable).filter(Boolean))].map((v) => part(v, 'string'))
          : []
    const whole = { name: base, label: title, type: parts.length ? 'json' : 'string', description: 'box output' }
    return [whole, ...parts]
  })
}

// Fields a condition row may read: state variables, tool inputs.
export function fieldCatalog(variables, params = []) {
  return [
    ...variables.filter((v) => v.name).map((v) => ({ key: `state.${v.name}`, label: v.label || v.name, kind: v.type, group: v.label ? 'Box outputs' : 'Variables' })),
    ...params.filter((p) => p.name).map((p) => ({ key: `args.${p.name}`, label: p.name, kind: p.type, group: 'Tool inputs' })),
  ]
}

export const kindsOf = (fields) => Object.fromEntries(fields.map((f) => [f.key, f.kind]))

export const slug = (s, fallback = 'x') =>
  (s || '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/ı/g, 'i')
    .replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 40) || fallback

export const uid = (prefix) => `${prefix}_${Math.random().toString(36).slice(2, 8)}`

// Box ids count up per type inside one canvas: llm_1, llm_2, … (one more than the highest already there).
export const nextNodeId = (nodes, type) => {
  const re = new RegExp(`^${type}_(\\d+)$`)
  const max = nodes.reduce((m, n) => { const r = re.exec(n.id); return r ? Math.max(m, Number(r[1])) : m }, 0)
  return `${type}_${max + 1}`
}

// Built in, read only: the backend keeps it up to date (USER_MESSAGE in backend/app/schema.py).
export const USER_MESSAGE = { name: 'user_message', type: 'string', description: 'what the user said last' }
// Built in, read only (SECTIONS in backend/app/schema.py): {section title: times selected} over the conversation.
export const SECTIONS = { name: 'sections', type: 'json', description: 'how many times each agent section was selected' }

// Built in, read only (EXIT_REASON in backend/app/schema.py): the name of the exit condition an agent
// left by, "" when it answered. A Router after the Select dot chooses with it.
export const EXIT = { name: 'exit', type: 'string', description: 'why an agent left from Select (its exit condition)' }

// An agent exit condition written as "<section> selected N times".
export const sectionCountExpr = (title, times) => `(state.sections or {}).get(${JSON.stringify(title)}, 0) >= ${Number(times) || 1}`

// Variables declared on the State box.
export function variablesOf(project) {
  const entry = project?.flow?.nodes?.find((n) => n.type === 'state')
  return (entry?.data?.variables || []).filter((v) => v.name)
}

export function parseDefault(v) {
  const raw = v.default
  if (raw === null || raw === undefined || raw === '') {
    return { string: '', number: 0, integer: 0, boolean: false, json: null }[v.type] ?? ''
  }
  if (typeof raw !== 'string') return raw
  if (v.type === 'integer') return parseInt(raw, 10) || 0
  if (v.type === 'number') return parseFloat(raw) || 0
  if (v.type === 'boolean') return ['true', '1', 'yes'].includes(raw.toLowerCase())
  if (v.type === 'json') { try { return JSON.parse(raw) } catch { return raw } }
  return raw
}

// A knowledge tool stores only its base's id: its name and description are the base's
// (mirrors resolve_tool in backend/app/compiler/tools.py). Other tools are as stored.
export function toolView(data, kbById) {
  if (data.kind !== 'knowledge') return data
  const kb = kbById[data.kb_id]
  return { ...data, name: kb?.tool_name || '', title: kb?.name || 'Missing knowledge base', description: kb?.description || '' }
}
