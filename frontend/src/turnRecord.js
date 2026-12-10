import { callName, describe } from './Trace.jsx'

// One turn's record built from its events: what the canvas lights up, the trace tree (TraceView) and
// the prompts sent to the model (SentView). The test chat feeds it live events.

const show = (v) => (typeof v === 'string' ? v : JSON.stringify(v))

export function newTurn() {
  return { flow: {}, routes: {}, agents: {}, trace: [], sent: [], spans: [], said: [], firstWord: null, firstReply: null, ms: null, _calls: {}, _streams: {} }
}

export function agentOf(turn, node) {
  turn.agents[node] ??= { selected: {}, tools: new Set(), active: [], phase: null, seen: new Set() }
  return turn.agents[node]
}

// Which part of an agent box is working now: select (sections) → think (model) → tools → … → reply.
// The agent box lights that slice; `seen` keeps every slice the turn went through.
function phase(turn, node, p) {
  const a = agentOf(turn, node)
  a.phase = p
  if (p) { a.seen.add(p); a.last = p }
}

// Adds one event, which arrived `at` ms after the turn began. Each step's end is when its event
// arrived; its start is that minus its duration.
export function recordEvent(turn, ev, at, titleOf) {
  const span = (x) => { turn.spans.push({ ...x, end: at }) }
  // Every text that reached the user, with when: the trace marks the step that produced it.
  const said = (x) => {
    if (turn.firstReply == null) turn.firstReply = x.at
    turn.said.push(x)
  }
  switch (ev.type) {
    case 'node': {
      const f = (turn.flow[ev.node] ??= { order: Object.keys(turn.flow).length })
      Object.assign(f, { status: ev.status, ms: ev.ms ?? f.ms, error: ev.error })
      if (ev.status !== 'start' && turn.agents[ev.node]) phase(turn, ev.node, null)
      if (ev.status !== 'start') span({ kind: 'box', node: ev.node, order: f.order, name: titleOf(ev.node) + (ev.status === 'waiting' ? ' · waits for the user' : ev.status === 'error' ? ' · failed' : ''),
        ms: ev.ms, failed: ev.status === 'error', rows: ev.error ? [['Error', ev.error]] : [] })
      break
    }
    case 'token': {
      if (turn.firstWord == null) turn.firstWord = at
      if (turn.agents[ev.node]) phase(turn, ev.node, 'reply')
      const s = turn._streams
      if (!s[ev.id]) said(s[ev.id] = { node: ev.node, at, text: '', streamed: true })
      s[ev.id].text += ev.text
      break
    }
    case 'message': {
      // The final text of a streamed reply closes it; otherwise the message arrives whole.
      const progress = ev.kind === 'progress'
      if (!progress && turn.agents[ev.node]) phase(turn, ev.node, 'reply')
      const open = turn.said.findLast((x) => x.streamed && !x.closed && x.node === ev.node)
      if (open) Object.assign(open, { closed: true, text: ev.text, progress })
      else said({ node: ev.node, at, text: ev.text, progress })
      break
    }
    case 'tool':
      if (ev.phase === 'call') {
        agentOf(turn, ev.node).tools.add(ev.name)
        phase(turn, ev.node, 'tools')
        agentOf(turn, ev.node).tool = ev.name  // the tool running now, shown on the Tools slice
        turn._calls[ev.id] = ev.args
      } else {
        span({ kind: 'tool', node: ev.node, name: ev.name, ms: ev.ms, input: turn._calls[ev.id] ?? null, output: ev.content,
          rows: ev.vars && Object.keys(ev.vars).length ? [['Sets', Object.entries(ev.vars).map(([k, v]) => `${k} = ${show(v)}`).join(', ')]] : [] })
      }
      break
    case 'trace': {
      if (ev.event === 'sent') { turn.sent.push(ev); break }
      turn.trace.push(ev)
      if (ev.event === 'status' && ev.status === 'acknowledged') phase(turn, ev.node, 'select')
      else if (ev.event === 'stage' && ev.stage === 'selection.recheck') phase(turn, ev.node, 'select')
      else if (ev.event === 'stage' && ev.stage === 'reply.step') { phase(turn, ev.node, 'think'); agentOf(turn, ev.node).step = ev.step }
      else if (ev.event === 'stage' && ev.stage === 'exit') agentOf(turn, ev.node).exit = ev.exit  // the Select connection taken
      if (ev.event === 'model_call') {
        span({ kind: ev.route?.startsWith('embedding') ? 'embed' : 'llm', node: ev.node, name: callName(ev.route), model: ev.model, ms: ev.ms,
          tokens: ev.input_tokens != null ? `${ev.input_tokens} in${ev.output_tokens != null ? ` · ${ev.output_tokens} out` : ''}` : '', raw: ev })
      } else if (ev.event === 'knowledge') {
        span({ kind: 'kb', node: ev.node, name: `Search “${ev.kb}”`, ms: ev.ms, input: ev.query, rows: [['Found', `${ev.results} result${ev.results === 1 ? '' : 's'}`]], raw: ev })
      } else {
        const d = describe(ev, titleOf)
        if (d) span({ kind: 'event', node: ev.node, ...d, raw: ev })
      }
      if (ev.event === 'route') {
        turn.routes[ev.node] = ev.route
      } else if (ev.event === 'stage' && ev.stage === 'selection.resolved') {
        const a = agentOf(turn, ev.node)
        for (const s of ev.selected || []) a.selected[s.instruction] = s.why || s.by
        a.active = ev.active_set || []
      }
      break
    }
    case 'done':
      turn.ms = ev.ms
      // A reply that was neither streamed nor sent as a message reaches the user with the result.
      if (turn.firstReply == null && ev.messages?.some((m) => m.role === 'assistant')) turn.firstReply = at
      break
    default:
  }
  return turn
}
