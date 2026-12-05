import { Check, Field, JText } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'instruction', order: 0,
  label: 'Instruction', icon: '📋', color: '#0ea5e9',
  hint: 'When this happens, do that',
  help: '“When” describes the situation (empty = always). “Then” says what to do. Connect tools it may use, a Condition to limit it, or other instructions to order them.',
  data: () => ({ title: 'New instruction', when: '', then: '', importance: 'normal', priority: 0, check_reply: false, check_tool_calls: false, trigger_examples: [], non_trigger_examples: [] }),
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
    {(d.importance === 'high' || d.importance === 'low' || d.check_reply || d.check_tool_calls) && <div className="chips">
      {d.importance === 'high' && <span className="tag hi">high importance</span>}
      {d.importance === 'low' && <span className="tag">always in prompt</span>}
      {d.check_reply && <span className="tag">checks reply</span>}
      {d.check_tool_calls && <span className="tag">checks tool calls</span>}
    </div>}
  </Shell>
}

const lines = (a) => (a || []).join('\n')
const unlines = (s) => s.split('\n')

function Editor({ d, set, ctx }) {
  return <>
    <Field label="When" hint="The situation in plain words. Empty = always applies.">
      <JText rows={2} value={d.when} onChange={(when) => set({ when })} placeholder="the user says a card was lost or stolen" variables={ctx.readable} />
    </Field>
    <Field label="Then" hint="What the agent should do. Step by step is fine.">
      <JText rows={5} value={d.then} onChange={(then) => set({ then })} variables={ctx.readable} />
    </Field>
    <div className="row">
      <Field label="Importance">
        <select value={d.importance || 'normal'} onChange={(e) => set({ importance: e.target.value })}>
          <option value="low">Low — always in the prompt, never checked</option>
          <option value="normal">Normal</option>
          <option value="high">High — checked carefully</option>
        </select>
      </Field>
      <Field label="Priority" hint="Higher wins a tie."><input type="number" value={d.priority ?? 0} onChange={(e) => set({ priority: Number(e.target.value) || 0 })} /></Field>
    </div>
    <div className="col-checks">
      <Check checked={d.check_reply} onChange={(check_reply) => set({ check_reply })}>Check the reply follows it</Check>
      <Check checked={d.check_tool_calls} onChange={(check_tool_calls) => set({ check_tool_calls })}>Check its tool calls before they run</Check>
    </div>
    <details className="more-box">
      <summary>Example messages <small>help the quick pre-filter</small></summary>
      <Field label="Messages where it applies" hint="One per line. Generated automatically if empty.">
        <textarea rows={3} value={lines(d.trigger_examples)} onChange={(e) => set({ trigger_examples: unlines(e.target.value) })} />
      </Field>
      <Field label="Messages where it does not apply">
        <textarea rows={3} value={lines(d.non_trigger_examples)} onChange={(e) => set({ non_trigger_examples: unlines(e.target.value) })} />
      </Field>
    </details>
  </>
}

export default { ...def, Box, Editor }
