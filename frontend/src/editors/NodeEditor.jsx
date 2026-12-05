import { ALL_DEFS } from '../nodes/index.js'
import { outputName } from '../logic.js'
import { Field } from './widgets.jsx'

// The side panel for the selected box: the shared header, then the box type's own Editor.

export default function NodeEditor({ node, onChange, onClose, ctx }) {
  const def = ALL_DEFS[node.type]
  const Editor = def.Editor
  const set = (patch) => onChange(node.id, patch)
  const issues = node.data._issues || []
  return <div className="editor" onKeyDown={(e) => e.stopPropagation()}>
    <div className="editor-h" style={{ borderColor: def.color }}>
      <span>{def.icon} {def.label}</span>
      <button className="x big" onClick={onClose}>×</button>
    </div>
    <div className="editor-b">
      {issues.map((i, k) => <div key={k} className={i.level === 'error' ? 'error-box' : 'warn-box'}>⚠ {i.message}</div>)}
      {def.titleField !== false && <Field label="Title"><input value={node.data.title || ''} onChange={(e) => set({ title: e.target.value })} /></Field>}
      <div className="tiny help">{def.helpFor?.(node.data) || def.help}</div>
      <Editor d={node.data} set={set} ctx={ctx} id={node.id} />
      {def.canvas === 'flow' && def.output !== false && <div className="tiny" style={{ marginTop: 14 }}>Output: <code>state.{outputName(node.id)}</code></div>}
    </div>
  </div>
}
