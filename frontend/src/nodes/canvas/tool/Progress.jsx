import { Field } from '../../../editors/widgets.jsx'

// What the user sees before the tool runs: this text, exactly as written, or nothing.
export default function Progress({ d, set }) {
  return <Field label="Message before running" hint="Shown to the user exactly as written, just before the tool runs. Empty = nothing is said.">
    <input value={d.progress_text || ''} placeholder="Checking your card…" onChange={(e) => set({ progress_text: e.target.value })} />
  </Field>
}
