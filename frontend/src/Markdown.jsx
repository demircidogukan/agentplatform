// A prompt's own lines, nothing added or dropped: headings and list items are only styled.
// "- [box_id] …" shows the box's title in place of the id.
export default function Markdown({ text, titleOf }) {
  return <div className="pv-md">{text.split('\n').map((line, i) => {
    const h = /^(#{1,6})\s+(.*)$/.exec(line)
    if (h) return <div key={i} className={`pv-h pv-h${Math.min(h[1].length, 3)}`}>{h[2]}</div>
    const item = /^- \[([^\]]+)\]\s?(.*)$/.exec(line)
    if (item) return <div key={i} className="pv-item"><span className="pv-id" title={item[1]}>{titleOf(item[1])}</span>{item[2]}</div>
    return line.trim() ? <div key={i} className="pv-line">{line}</div> : <div key={i} className="pv-gap" />
  })}</div>
}
