import { Field, JText, SYS } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell, clip } from '../../shared.jsx'

const def = {
  type: 'context_value', order: 4,
  label: 'Context value', icon: '📌', color: '#8b5cf6', dots: { in: false, out: false },
  hint: 'A fact the agent always sees',
  help: 'Rendered each turn (Jinja over variables) and shown to the agent as context, e.g. the customer tier or today’s date.',
  data: () => ({ title: '', name: '', value: '', description: '' }),
  // the “where does this apply” line under the box
  scope: () => ({ text: '🌐 Shown to the agent every turn' }),
}

function Box(p) {
  const d = p.data
  return <Shell {...p} def={def}>
    <Line k={d.name || '…'}><Pretty text={d.value} n={80} /></Line>
    {d.description && <div className="tiny">{clip(d.description, 80)}</div>}
  </Shell>
}

function Editor({ d, set, ctx }) {
  return <>
    <Field label="Name"><input value={d.name || ''} placeholder="customer_tier" onChange={(e) => set({ name: e.target.value })} /></Field>
    <Field label="Value" hint="Rendered each turn."><JText rows={2} value={d.value} onChange={(value) => set({ value })} variables={ctx.readable} extra={SYS} /></Field>
    <Field label="Description"><input value={d.description || ''} onChange={(e) => set({ description: e.target.value })} /></Field>
  </>
}

export default { ...def, Box, Editor }
