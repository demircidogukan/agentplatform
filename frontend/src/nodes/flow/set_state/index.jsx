import { Updates } from '../../../editors/widgets.jsx'
import { Line, Shell, clip } from '../../shared.jsx'

const def = {
  type: 'set_state', order: 4,
  label: 'Set variables', icon: '🧮', color: '#7c3aed',
  hint: 'Change variables, no AI',
  help: 'Sets, adds to, copies (a box output or a variable) or computes variables, then goes on.',
  data: () => ({ title: 'Set variables', updates: [{ variable: '', action: 'set', input: '' }] }),
}

function Box(p) {
  const ups = (p.data.updates || []).filter((u) => u.variable)
  return <Shell {...p} def={def}>
    {ups.length ? ups.slice(0, 5).map((u, i) => <Line key={i} k={u.variable}>{u.action === 'add' ? `+ ${u.input}` : u.action === 'copy' ? <code>{clip(`← ${String(u.input ?? '').replace(/^state\./, '')}`, 40)}</code> : u.action === 'formula' ? <code>{clip(String(u.input ?? ''), 40)}</code> : `= ${u.input ?? ''}`}</Line>)
      : <div className="warn">Nothing to set yet</div>}
  </Shell>
}

function Editor({ d, set, ctx }) {
  const sources = ctx.readable.map((v) => ({ value: `state.${v.name}`, label: v.label || v.name }))
  return <>
    <div className="hint-box">Runs in order, no AI. “copy” takes a box’s output or a variable. A formula is a Jinja expression: <code>state.x</code>, <code>today</code>.</div>
    <Updates items={d.updates} onChange={(updates) => set({ updates })} variables={ctx.variables} sources={sources} formulaHint="state.visits + 1" />
  </>
}

export default { ...def, Box, Editor }
