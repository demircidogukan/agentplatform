import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'instruction', order: 0,
  label: 'Instruction', icon: '📋', color: '#0ea5e9',
  hint: 'When this happens, do that',
  help: '“When” describes the situation (empty = always). “Then” says what to do. Connect tools it may use, a Condition to limit it, or other instructions to order them.',
  data: () => ({ title: 'New instruction', when: '', then: '', keep_open: 'turn', keep_turns: 3 }),
  // the “where does this apply” line under the box
  scope: ({ node, linked, edges, byId, list }) => {
    const conds = linked.filter((n) => n.type === 'condition')
    const after = edges.filter((e) => e.target === node.id && byId[e.source]?.type === 'instruction' && (e.data?.kind || 'requires') === 'requires').map((e) => byId[e.source])
    if (conds.length) return { text: `⚡ Only while: ${list(conds)}` }
    if (after.length) return { text: `⏭ After: ${list(after)}` }
    if (!node.data.when?.trim()) return { text: '🌐 Always applies' }
    return { text: '🧠 Applies when the situation matches' }
  },
}

function Box(p) {
  const d = p.data
  return <Shell {...p} def={def}>
    {d.when ? <Line k="When"><Pretty text={d.when} n={90} /></Line> : null}
    {d.then ? <Line k="Then"><Pretty text={d.then} n={130} /></Line> : <div className="warn">Nothing to do yet</div>}
  </Shell>
}

// No side-panel Editor: a section is edited in the agent's prompt list (AgentBuilder).
export default { ...def, Box }
