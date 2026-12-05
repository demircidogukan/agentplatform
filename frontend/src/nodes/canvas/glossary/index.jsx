import { List } from '../../../editors/widgets.jsx'
import { Line, Shell, clip } from '../../shared.jsx'

const def = {
  type: 'glossary', order: 3,
  label: 'Glossary', icon: '🏷️', color: '#64748b', dots: { in: false, out: false },
  hint: 'Words the agent must understand',
  help: 'Company terms, product names and abbreviations. The relevant ones are added to the prompt each turn.',
  data: () => ({ title: 'Glossary', terms: [{ name: '', description: '', synonyms: '' }] }),
  // the “where does this apply” line under the box
  scope: () => ({ text: '🌐 Relevant terms are added each turn' }),
}

function Box(p) {
  const terms = p.data.terms || []
  return <Shell {...p} def={def}>
    {terms.filter((t) => t.name).length === 0 && <div className="warn">No terms yet</div>}
    {terms.filter((t) => t.name).slice(0, 6).map((t, i) => <Line key={i} k={t.name}>{clip(t.description, 70)}</Line>)}
    {terms.length > 6 && <div className="tiny">+{terms.length - 6} more</div>}
  </Shell>
}

function Editor({ d, set }) {
  return <List items={d.terms || []} onChange={(terms) => set({ terms })} addLabel="Add term"
    make={() => ({ name: '', description: '', synonyms: '' })}
    render={(t, st) => <div className="var-edit">
      <input placeholder="term, e.g. FAST" value={t.name} onChange={(e) => st({ name: e.target.value })} />
      <textarea rows={2} placeholder="what it means" value={t.description} onChange={(e) => st({ description: e.target.value })} />
      <input placeholder="also called (comma separated)" value={Array.isArray(t.synonyms) ? t.synonyms.join(', ') : t.synonyms || ''} onChange={(e) => st({ synonyms: e.target.value })} />
    </div>} />
}

export default { ...def, Box, Editor }
