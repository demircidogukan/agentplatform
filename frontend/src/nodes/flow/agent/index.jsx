import { Check, Field, JText, ModelSelect, SYS } from '../../../editors/widgets.jsx'
import { sectionCountExpr } from '../../../logic.js'
import { useEffect, useState } from 'react'
import { Handle, Position, useReactFlow } from '@xyflow/react'

const def = {
  type: 'agent', order: 1, endsTurn: true,
  exitHandles: ['select'],  // twin of exit_handles on the backend box: leaves before the agent said anything
  label: 'Agent', icon: '🤖', color: '#dc0005',
  hint: 'Talks, uses tools, follows instructions',
  help: 'A tool-using agent. Click a part of its wheel to set that part up: Prompt, Select, Think (the middle), Tools or Reply.',
  data: () => ({
    title: 'Agent', name: 'Assistant', description: 'You help users politely and briefly.', prompt: '{{ state.user_message }}', model: null, engine_models: {},
    max_steps: 10, history: 'shared',
    canvas: { nodes: [], edges: [] },
  }),
}

// The agent is not one step: every user message runs through this wheel. Think (the model) is the
// hub; every arrow leaves a part from its middle: Select → Think ⇄ Tools left to right, Think → Reply
// down. Prompt and Select are one piece in two colours: Select picks from the Prompt's sections.
// The test chat lights the part working now. A click opens only that part (App reads `data-part`):
// Prompt and Tools open their list, Select, Think (the middle) and Reply their settings.
const SLICES = [
  { k: 'select', label: 'Select', from: 139, to: 221, hint: 'Picks the prompt sections that fit this message. Click: how it picks, and where the flow goes instead of answering.' },
  { k: 'tools', label: 'Tools', from: -41, to: 41, count: 'tool', hint: 'Runs the tools the model asked for; their results go back to Think. Click: the tools.' },
  { k: 'reply', label: 'Reply', from: 49, to: 131, hint: 'Writes the answer; goes on to the Response block. Click: streaming and phone voice.' },
  { k: 'prompt', label: 'Prompt', from: -131, to: -49, count: 'instruction', hint: "The agent's role and its sections; Select picks from them. Click: the prompt." },
]
const clipName = (s, n = 13) => (s.length > n ? s.slice(0, n - 1) + '…' : s)
const SIZE = 200, C = SIZE / 2, R = 74
const pt = (deg) => { const a = (deg * Math.PI) / 180; return `${(C + R * Math.cos(a)).toFixed(1)} ${(C + R * Math.sin(a)).toFixed(1)}` }
// Four equal slices with equal gaps. The bottom one runs right to left so its label is not upside
// down; `grow` widens the outline. The gap between Select and Prompt is bridged (BRIDGE) so the two
// read as one piece: Select picks from the Prompt's sections.
const arc = (s, grow = 0) => {
  const a = s.from - grow, b = s.to + grow
  return s.from >= 45 && s.to <= 135 ? `M ${pt(b)} A ${R} ${R} 0 0 0 ${pt(a)}` : `M ${pt(a)} A ${R} ${R} 0 0 1 ${pt(b)}`
}
const BRIDGE = `M ${pt(220)} A ${R} ${R} 0 0 1 ${pt(230)}`
const CORE = 33, INNER = R - 18  // Think in the middle; the slices' inner edge
const at = (deg, r) => { const a = (deg * Math.PI) / 180; return `${(C + r * Math.cos(a)).toFixed(1)} ${(C + r * Math.sin(a)).toFixed(1)}` }
const SIDE = Math.sqrt(CORE * CORE - 25).toFixed(1)  // where the two Tools arrows (5 above / below the middle) meet the hub
const ARROWS = {
  selectThink: `M ${C - INNER} ${C} L ${C - CORE - 2} ${C}`,
  toTools: `M ${C + +SIDE} ${C - 5} L ${C + INNER - 2} ${C - 5}`,
  fromTools: `M ${C + INNER} ${C + 5} L ${C + +SIDE + 2} ${C + 5}`,
  thinkReply: `M ${at(90, CORE)} L ${at(90, INNER - 2)}`,
}

function Box(p) {
  const { deleteElements } = useReactFlow()
  const canvas = p.data.canvas || { nodes: [] }
  const count = (t) => canvas.nodes.filter((n) => n.type === t).length
  const issues = p.data._issues || []
  const err = issues.find((i) => i.level === 'error')
  const turn = p.data._turn
  const seen = p.data._seen
  // A part that ends at once (a short reply in one piece) still shows: the last one stays lit a moment.
  const [linger, setLinger] = useState(null)
  useEffect(() => {
    if (p.data._phase || !p.data._last) { setLinger(null); return }
    setLinger(p.data._last)
    const t = setTimeout(() => setLinger(null), 900)
    return () => clearTimeout(t)
  }, [p.data._phase, p.data._last])
  const live = p.data._phase || linger
  const state = (k) => (k === 'prompt' ? (live === 'select' ? 'on' : seen?.has('select') ? 'seen' : '')
    : live === k ? 'on' : seen?.has(k) ? 'seen' : '')
  const looped = seen?.has('tools')
  const arrow = (k) => ({
    selectThink: live === 'think' && !looped ? 'on' : state('think') && 'seen',
    toTools: state('tools'),
    fromTools: live === 'think' && looped ? 'on' : state('tools') && 'seen',
    thinkReply: state('reply'),
  })[k]
  return (
    <div className={`fnode agent-ring ${p.selected ? 'sel' : ''} ${err ? 'err' : ''} ${turn ? 'turn-on' : ''} ${live ? 'live' : ''}`} style={{ '--c': def.color }}>
      {/* The dots sit on the card's edges: the message comes in at the top, the answer leaves at the
          bottom, leaving early goes out on the left, level with Select. */}
      <Handle type="target" position={Position.Top} title="The message comes in here" />
      <button className="node-x" title="Delete" onClick={(e) => { e.stopPropagation(); deleteElements({ nodes: [{ id: p.id }] }) }}>×</button>
      <div className="fnode-head"><span className="fnode-icon">{def.icon}</span><span className="fnode-kind">{def.label}</span>
        <span className="fnode-tail">
          {turn && <span className="turn-badge" title={turn.why || 'Took part in the last test-chat turn'}>{turn.label || '✓ This turn'}</span>}
          <span className="fnode-id" title="Node id — use it as state.nodes.<id>">{p.id}</span>
        </span></div>
      {p.data.title && <div className="fnode-title">{p.data.title}</div>}
      {/* The answer, on to the Response block. It must be the first source handle: saved edges without a
          sourceHandle attach to the first one. */}
      <Handle type="source" position={Position.Bottom} title="The answer goes on to the Response block" />
      <div className="ring-wrap">
      {/* Leaves after Select, before the agent says anything: may go anywhere (its condition is in the editor). */}
      <Handle type="source" id="select" position={Position.Left} className={`exit-dot ${p.data._exit ? 'taken' : ''}`}
        style={{ top: C }} title="Exit: where the flow goes when one of Select's exit conditions holds (one connection; a Router can read state.exit)" />
      <svg className="ring" viewBox={`0 0 ${SIZE} ${SIZE}`} width={SIZE} height={SIZE}>
        <defs>{['', '-seen', '-on'].map((v) => <marker key={v} id={`${p.id}-tip${v}`} viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4" markerHeight="4" orient="auto">
          <path d="M1 1 L8 5 L1 9 z" className={`arrow-tip${v}`} /></marker>)}</defs>
        <defs>
          {[['band', '#e4e0fb', '#eceef2'], ['edge', '#4b3fb0', '#3d4450']].map(([k, a, b]) =>
            <linearGradient key={k} id={`${p.id}-bridge-${k}`} gradientUnits="userSpaceOnUse" x1={C + R * Math.cos(221 * Math.PI / 180)} y1={C + R * Math.sin(221 * Math.PI / 180)}
              x2={C + R * Math.cos(229 * Math.PI / 180)} y2={C + R * Math.sin(229 * Math.PI / 180)}>
              <stop offset="0" stopColor={a} /><stop offset="1" stopColor={b} /></linearGradient>)}
        </defs>
        <path d={BRIDGE} className="bridge-edge" stroke={`url(#${p.id}-bridge-edge)`} />
        <path d={BRIDGE} className="bridge-band" stroke={`url(#${p.id}-bridge-band)`} />
        {SLICES.map((s) => {
          const n = s.count ? count(s.count) : null
          // While it runs Tools shows the tool being called (Think shows its step in the middle).
          const extra = live === s.k && s.k === 'tools' && p.data._tool ? ` · ${clipName(p.data._tool)}` : n != null ? ` · ${n}` : ''
          return <g key={s.k} data-part={s.k} className={`slice slice-${s.k} ${state(s.k)}`}>
            <title>{s.hint}</title>
            <path d={arc(s, 1.5)} className="edge" />
            <path id={`${p.id}-${s.k}`} d={arc(s)} className="band" />
            <text className="slice-label"><textPath href={`#${p.id}-${s.k}`} startOffset="50%" textAnchor="middle" dominantBaseline="central">
              {s.label}{extra}</textPath></text>
          </g>
        })}
        {Object.entries(ARROWS).map(([k, d]) => {
          const st = arrow(k)
          return <path key={k} d={d} className={`flow-arrow ${st}`} markerEnd={`url(#${p.id}-tip${st ? '-' + st : ''})`} />
        })}
        <g data-part="think" className={`think-core ${state('think')}`}>
          <title>Think: the model reads the selected sections and the conversation, then answers or calls tools. Click: its model and what it reads.</title>
          <circle cx={C} cy={C} r={CORE} className="core" />
          <text x={C} y={C - 4} textAnchor="middle" className="core-label">Think</text>
          <text x={C} y={C + 11} textAnchor="middle" className={`core-sub ${p.data._model ? '' : 'warn'}`}>
            {live === 'think' && p.data._step ? `step ${p.data._step}` : p.data._model ? clipName(p.data._model.split('/').pop(), 11) : 'pick a model'}</text>
        </g>
      </svg>
      </div>
      {issues.length > 0 && <div className={`fnode-err ${err ? '' : 'soft'}`}>{issues.slice(0, 3).map((i, k) => <div key={k}>⚠ {i.message}</div>)}</div>}
    </div>
  )
}

// How each engine role is shown, in display order. Which roles exist and which models fit them
// come from the server (GET /api/models: roles, role_rules); a role missing here is shown by its id.
const ROLE_TEXT = {
  relevance: ['Decision: which instructions apply', 'Picks the instructions that fit each message'],
  summarizer: ['History summary', 'Summarises long conversations'],
  embedding: ['Embedding: similarity', 'Used by Similarity checks'],
}

// [role, title, hint, rules] for the roles the server lists.
function engineRoles(catalog) {
  const roles = catalog?.roles || []
  const order = [...Object.keys(ROLE_TEXT).filter((r) => roles.includes(r)), ...roles.filter((r) => !ROLE_TEXT[r])]
  return order.map((r) => [r, ...(ROLE_TEXT[r] || [r, '']), catalog.role_rules?.[r] || { kinds: ['chat'], decisions_api: false }])
}

// Which settings belong to which slice of the ring (a click on a slice shows only those).
const FOCUS = {
  select: { title: 'Select', text: 'Before every answer the engine picks the prompt sections that fit the message. Here: the models it uses for that, and where the flow goes instead of answering.', roles: ['relevance', 'embedding'] },
  think: { title: 'Think', text: 'The conversation model reads the selected sections and the conversation, then answers or calls tools, step by step.', roles: ['summarizer'] },
  reply: { title: 'Reply', text: 'How the answer reaches the user, and how a phone call listens and speaks. A message before a tool runs is set on that tool.', roles: [] },
}

// How a phone call listens and speaks while this agent is the one talking (backend: schema.VoiceSettings,
// app/phone/). Kept in `data.voice`; what is not there has the default.
const VOICE_DEFAULTS = { stt_model: '', language: 'tr', speed: 1, barge_in: true, smart_turn: true, max_pause_ms: 2000, end_pause_ms: 750, isolate: false }
// Speech-to-text models (backend/app/voice.py). Word errors on phone audio (8 kHz A-law): 100 Turkish FLEURS
// test clips, tr-norm-v1, RTX 3050; time per ~12 s clip. stt-large and stt-small: 20 clean clips, older run.
const STT_MODELS = [
  ['', 'Phone default', '"stt_model" in phone.json (Whisper large-v3-turbo unless changed)'],
  ['stt', 'Whisper large-v3-turbo', 'phone 12.0% word errors (clean 5.8%) · ~0.55 s · GPU'],
  ['stt-balbal', 'balbal-v2-manas', 'phone 7.8% (clean 5.9%) · ~0.25 s · CPU · needs "balbal serve" running · free under $1M revenue, "Powered by balbal"'],
  ['stt-bitig', 'bitig-large-v1.0 (Whisper large-v3 Turkish)', 'phone 6.8% (clean 4.2%) · slow: ~4 s on a 6 GB GPU · Apache-2.0'],
  ['stt-large', 'Whisper large-v3 Turkish', 'clean 7.0% · ~2 s · GPU'],
  ['stt-mihu', 'turkish-stt-66m-v2 (mihu)', 'phone 15.1% (clean 6.1%) · CPU · not open source: "Powered by mihu", under $500k revenue'],
  ['stt-small', 'Whisper small', 'clean 17.4% · ~0.2 s'],
]

function PhoneVoice({ d, set, open }) {
  const v = { ...VOICE_DEFAULTS, ...(d.voice || {}) }
  const put = (patch) => set({ voice: { ...(d.voice || {}), ...patch } })
  const slider = (key, min, max, step, text) => <div className="slider-row">
    <input type="range" min={min} max={max} step={step} value={v[key]} onChange={(e) => put({ [key]: Number(e.target.value) })} />
    <span>{text}</span>
  </div>
  return <details className="more-box phone-voice" open={open || undefined}>
    <summary>Phone call voice</summary>
    <div className="tiny" style={{ marginBottom: 10 }}>Used when the flow answers a phone call, while this agent is the one talking.</div>
    <Field label="Speech to text" hint={STT_MODELS.find(([id]) => id === v.stt_model)?.[2]}>
      <select value={v.stt_model} onChange={(e) => put({ stt_model: e.target.value })}>
        {STT_MODELS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
      </select>
    </Field>
    <Field label="Caller’s language">
      <select value={v.language} onChange={(e) => put({ language: e.target.value })}>
        <option value="tr">Turkish</option><option value="en">English</option><option value="auto">Detect</option>
      </select>
    </Field>
    <Field label="Speech speed">{slider('speed', 0.7, 1.5, 0.05, `${Number(v.speed).toFixed(2)}×`)}</Field>
    <Check checked={v.barge_in} onChange={(barge_in) => put({ barge_in })}>Caller can interrupt the reply</Check>
    <Check checked={v.smart_turn} onChange={(smart_turn) => put({ smart_turn })}>Smart end of turn (Smart Turn model)</Check>
    {v.smart_turn
      ? <Field label="Longest pause" hint="This long a pause ends the caller’s turn whatever the model says.">{slider('max_pause_ms', 1000, 3500, 100, `${v.max_pause_ms} ms`)}</Field>
      : <Field label="Pause that ends a turn">{slider('end_pause_ms', 400, 1600, 50, `${v.end_pause_ms} ms`)}</Field>}
    <Check checked={v.isolate} onChange={(isolate) => put({ isolate })}>Isolate the caller’s voice (VoxLock)</Check>
    <div className="tiny">Learns the voice from the caller’s first sentences (about 3 s of speech), then turns down other voices and noise.
      On a phone line it is <b>not</b> sure: in tests it removed another person speaking alone for 3 of 4 pairs of voices, and it can
      cut off a caller who is far from the phone in an echoing room. Trained on English. Takes most of a CPU core during the call.</div>
  </details>
}

// The system prompt (role, sections) and tools open from the ring; this holds the rest of the settings.
function Editor({ d, set, ctx, id }) {
  const engine = d.engine_models || {}
  const setEngine = (patch) => set({ engine_models: { ...engine, ...patch } })
  const roles = engineRoles(ctx.catalog)
  const missing = roles.filter(([k]) => !engine[k]).length
  const focus = FOCUS[ctx.agentFocus] ? ctx.agentFocus : null
  const role = ([k, label, help, rules]) => <Field key={k} label={label} hint={help}>
    <ModelSelect value={engine[k]} models={ctx.models} kind={rules.kinds[0]} llms={rules.kinds.includes('chat')} decisionsApi={rules.decisions_api}
      onChange={(v) => setEngine(k === 'relevance' ? { [k]: v, batch_relevance: null } : { [k]: v })} />
  </Field>
  const think = <>
    <Field label="Agent name" hint="How the agent refers to itself."><input value={d.name || ''} onChange={(e) => set({ name: e.target.value })} /></Field>
    <Field label="User prompt" hint="The model reads this as the user’s message; the chat history keeps what the user really wrote.">
      <JText rows={3} value={d.prompt || ''} onChange={(prompt) => set({ prompt })} variables={ctx.readable} extra={SYS} />
    </Field>
    <Field label="Conversation history" hint={d.history === 'own'
      ? 'Sees only the turns this agent answered: no fixed replies, questions or other agents. Its history and summary are its own.'
      : 'Sees the whole conversation as the user does: fixed replies, questions and other agents included.'}>
      <select value={d.history || 'shared'} onChange={(e) => set({ history: e.target.value })}>
        <option value="shared">Shared: the whole conversation</option>
        <option value="own">Own: only the turns it answered</option>
      </select>
    </Field>
    <Field label="Conversation model" hint="Talks with the user: writes the replies and decides tool calls.">
      <ModelSelect value={d.model} onChange={(model) => set({ model })} models={ctx.models} />
    </Field>
    <Field label="Max tool steps per turn" hint="How many times it may go round Think ⇄ Tools before it must answer.">
      <input type="number" min={1} max={50} value={d.max_steps ?? 10} onChange={(e) => set({ max_steps: Number(e.target.value) || 1 })} /></Field>
  </>
  const reply = ctx.interactive ? <>
    <div style={{ marginBottom: 12 }}><Check checked={d.stream !== false} onChange={(stream) => set({ stream })}>Stream</Check></div>
    <PhoneVoice d={d} set={set} open={focus === 'reply'} />
  </> : <div className="tiny" style={{ marginBottom: 12 }}>This project is not a chat: the answer is returned in one piece.</div>

  if (focus) {
    const f = FOCUS[focus]
    return <>
      <div className="focus-h"><b>{f.title}</b><button className="link" onClick={() => ctx.setAgentFocus(null)}>All settings</button></div>
      <div className="tiny" style={{ marginBottom: 12 }}>{f.text}</div>
      {focus === 'think' && think}
      {focus === 'reply' && reply}
      {roles.filter(([k]) => f.roles.includes(k)).map(role)}
      {focus === 'select' && <ExitConditions d={d} set={set} ctx={ctx} id={id} />}
    </>
  }
  return <>
    {think}
    <details className="more-box" open={missing > 0 || undefined}>
      <summary>Other models <small className={missing ? 'warn' : ''}>{missing ? `${missing} to pick` : 'all picked'}</small></summary>
      <div className="tiny" style={{ marginBottom: 8 }}>The instruction engine makes its own, smaller model calls. Pick one for each; a model has to be added in ⚙ Models before it can be picked.</div>
      {roles.map(role)}
    </details>
    {ctx.interactive && reply}
    <ExitConditions d={d} set={set} ctx={ctx} id={id} />
    <div className="row">
      <button className="primary wide" onClick={() => ctx.openCanvas(id, 'prompt')}>📝 Edit the prompt</button>
      <button className="primary wide" onClick={() => ctx.openCanvas(id, 'tools')}>🔧 Edit the tools</button>
    </div>
  </>
}

// Select's exit conditions: none at first, each added with "+". Checked in order right after the
// sections are picked; the first that holds stops the agent before it answers, writes its name to
// state.exit and the flow goes on along the one connection from the Select dot (often to a Router).
function ExitConditions({ d, set, ctx, id }) {
  const exits = d.exits || []
  const sections = [...new Set((d.canvas?.nodes || []).filter((n) => n.type === 'instruction' && (n.data.then || '').trim())
    .map((n) => n.data.title || n.id))]
  const line = ctx.flow?.edges.find((e) => e.source === id && e.sourceHandle === 'select')
  const target = line && ctx.flow.nodes.find((n) => n.id === line.target)
  const put = (i, patch) => set({ exits: exits.map((x, k) => (k === i ? { ...x, ...patch } : x)) })
  const bySection = (section, times) => (section
    ? { section, times, when: sectionCountExpr(section, times) }
    : { section: null, times: null })
  // A new one starts empty: the user names it and picks a section or writes a condition.
  const add = () => set({ exits: [...exits, { id: `x_${Math.random().toString(36).slice(2, 8)}`, name: `Exit ${exits.length + 1}`, when: '', section: null, times: null }] })
  return <div className="exit-box">
    <div className="exit-h"><b>Exit conditions</b><button className="link" onClick={add}>+ Add</button></div>
    <div className="tiny" style={{ marginBottom: 8 }}>{exits.length === 0
      ? 'None: the agent always answers. Add one to stop it before it answers, for example when a section was picked 3 times.'
      : line ? <>When one holds the agent does not answer: <code>state.exit</code> gets its name and the flow goes on to <b>{target?.data.title || target?.type || line.target}</b>.</>
        : <>⚠ Nothing is connected yet: drag from the dot on the Select slice (to a Router that reads <code>state.exit</code>, or straight to a reply).</>}</div>
    {exits.map((x, i) => <div key={x.id || i} className="exit-row">
      <div className="exit-name">
        <input value={x.name || ''} placeholder="Name (what state.exit says)" onChange={(e) => put(i, { name: e.target.value })} />
        <button className="exit-del" title="Remove" onClick={() => set({ exits: exits.filter((_, k) => k !== i) })}>×</button>
      </div>
      <div className="exit-when">
        <select value={x.section || ''} onChange={(e) => put(i, bySection(e.target.value, x.times || 3))}>
          <option value="">Condition written by hand ↓</option>
          {sections.map((t) => <option key={t} value={t}>Section “{t}” picked</option>)}
        </select>
        {x.section && <label className="exit-times"><input type="number" min={1} max={99} value={x.times || 1}
          onChange={(e) => put(i, bySection(x.section, Math.max(1, Number(e.target.value) || 1)))} /> times</label>}
      </div>
      {!x.section && <JText single mono value={x.when || ''} onChange={(when) => put(i, { when })} variables={ctx.readable}
        placeholder='state.kyc == "failed"' />}
    </div>)}
  </div>
}

export default { ...def, Box, Editor }
