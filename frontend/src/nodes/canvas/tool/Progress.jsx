import { Field } from '../../../editors/widgets.jsx'

const MODES = { ai: 'AI writes it', text: 'My own text', none: 'Nothing' }

// What the user sees before the tool runs.
export default function Progress({ d, set }) {
  const mode = d.progress || 'ai'
  return <>
    <Field label="Message before running" hint="The agent’s “Progress messages” setting still decides when a message may show.">
      <select value={mode} onChange={(e) => set({ progress: e.target.value })}>
        {Object.entries(MODES).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
    </Field>
    {mode === 'text' && <Field label="Text" hint="Shown exactly as written, with no model cost. Empty = nothing.">
      <input value={d.progress_text || ''} placeholder="Checking your card…" onChange={(e) => set({ progress_text: e.target.value })} />
    </Field>}
  </>
}
