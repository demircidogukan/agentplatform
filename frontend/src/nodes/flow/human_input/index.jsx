import { Field, JText } from '../../../editors/widgets.jsx'
import { Line, Pretty, Shell } from '../../shared.jsx'

const def = {
  type: 'human_input', order: 5, speaks: true,
  label: 'Ask the user', icon: '✋', color: '#be185d',
  hint: 'Waits for the next message',
  help: 'Sends the question (optional) and pauses the flow. The next user message is the answer: it is this box’s output and the flow continues from here instead of from State.',
  data: () => ({ title: 'Ask the user', prompt: '' }),
}

function Box(p) {
  const d = p.data
  return <Shell {...p} def={def}>
    {d.prompt ? <Line k="Asks"><span className="quote">“<Pretty text={d.prompt} n={90} />”</span></Line> : <div className="muted">Waits without asking</div>}
  </Shell>
}

function Editor({ d, set, ctx }) {
  return <>
    <Field label="Question" hint="Sent before waiting. Empty = wait silently.">
      <JText rows={3} value={d.prompt} onChange={(prompt) => set({ prompt })} variables={ctx.readable} />
    </Field>
    <div className="tiny" style={{ marginTop: 8 }}>The next user message is the answer, and the flow continues from this box instead of from State.</div>
  </>
}

export default { ...def, Box, Editor }
