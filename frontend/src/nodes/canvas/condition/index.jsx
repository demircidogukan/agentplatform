import { describeRows, fieldCatalog } from '../../../logic.js'
import { Conditions, Examples, Field, JText, Threshold, Words } from '../../../editors/widgets.jsx'
import { Line, Shell, clip } from '../../shared.jsx'

const def = {
  type: 'condition', order: 1,
  label: 'Condition', icon: '⚡', color: '#f59e0b',
  hint: 'Turns instructions on only while something is true',
  help: 'Check variables exactly (in code, no AI cost; re-checked after tools change them), describe a situation and let the AI decide, look for words in the message (in code), or compare the message with examples (similarity).',
  data: () => ({ title: 'New condition', mode: 'expression', conditions: [], match: 'all', expression: '', condition: '', words: [] }),
  // the “where does this apply” line under the box
  scope: ({ linked, list }) => {
    const on = linked.filter((n) => n.type === 'instruction')
    return on.length ? { text: `Switches: ${list(on)}` } : { text: '⚠ Not connected to anything', warn: true }
  },
}

function Box(p) {
  const d = p.data
  return <Shell {...p} def={def}>
    {d.mode === 'ai'
      ? <Line k="AI decides">“{clip(d.condition, 90)}”</Line>
      : d.mode === 'mention'
      ? <Line k="Word mentioned">{clip((d.words || []).join(', '), 90) || '—'}</Line>
      : d.mode === 'similarity'
      ? <Line k="Similarity">“{clip((d.examples || []).filter(Boolean).join(' · '), 90) || '—'}”</Line>
      : <Line k="True when">{d.conditions?.length ? <b>{describeRows(d.conditions, d.match)}</b> : <code>{clip(d.expression, 60) || '—'}</code>}</Line>}
    {d._setBy?.length > 0 && <Line k="Changed by">{d._setBy.map((t) => <span key={t} className="pill">{t}</span>)}</Line>}
  </Shell>
}

function Editor({ d, set, ctx }) {
  return <>
    <div className="seg">
      {[['expression', 'Check variables'], ['ai', 'AI decides'], ['mention', 'Word mentioned'], ['similarity', 'Similarity']].map(([k, l]) => <button key={k} className={d.mode === k ? 'on' : ''} onClick={() => set({ mode: k })}>{l}</button>)}
    </div>
    {d.mode === 'ai'
      ? <Field label="The situation" hint="Checked by the AI each turn, e.g. “the user is upset”.">
        <JText rows={3} value={d.condition || ''} onChange={(condition) => set({ condition })} variables={ctx.readable} />
      </Field>
      : d.mode === 'mention'
      ? <>
        <div className="hint-box">True when the last user message contains one of these words (a word may carry a suffix). Checked in code, no AI cost.</div>
        <Field label="Words" hint="Separated by commas."><Words value={d.words} onChange={(words) => set({ words })} /></Field>
      </>
      : d.mode === 'similarity'
      ? <>
        <div className="hint-box">True when the last user message is close to one of the examples. Uses the agent’s embedding model.</div>
        <Examples value={d.examples} onChange={(examples) => set({ examples })} />
        <Threshold value={d.threshold} onChange={(threshold) => set({ threshold })} />
      </>
      : <>
        <div className="hint-box">Checked in code every turn and again after a tool changes a variable. No AI cost.</div>
        <Conditions data={d} onChange={set} fields={fieldCatalog(ctx.readable)} />
      </>}
    <div className="tiny">Connect it above instructions: they apply only while it holds.</div>
  </>
}

// Tools that change a variable this condition reads (shown on the box).
const writes = (n) => new Set([...(n.data.cases || []).flatMap((c) => c.set_state || []), ...(n.data.set_state || [])].map((u) => u.variable).filter(Boolean))
const reads = (n) => new Set([...(n.data.expression || '').matchAll(/state\.(\w+)/g)].map((m) => m[1]))

export function setters(node, nodes) {
  if (node.type !== 'condition' || (node.data.mode || 'expression') !== 'expression') return []
  const r = reads(node)
  return nodes.filter((t) => t.type === 'tool' && [...writes(t)].some((v) => r.has(v))).map((t) => t.data.name)
}

export default { ...def, Box, Editor }
