import { useState } from 'react'
import { motion, useReducedMotion } from 'motion/react'
import { AnimatedNumber } from './Design'
import { bytes, title } from './api'
import type { MemoryEvent, SearchResult, Session } from './api'

const clock = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' })

function BudgetMeter({ label, value, limit }: { label: string; value: number; limit: number }) {
  const reduced = useReducedMotion()
  const ratio = Math.min(1, value / limit)
  const measurement = bytes(value) + ' / ' + bytes(limit)
  return <div className="budget-measure">
    <div><span>{label}</span><strong>{measurement}</strong></div>
    <div className="budget-track" role="meter" aria-label={label} aria-valuemin={0}
      aria-valuemax={limit} aria-valuenow={Math.min(value, limit)} aria-valuetext={measurement}>
      <motion.span initial={false} animate={{ scaleX: ratio }} transition={{ duration: reduced ? 0 : .64, ease: [0.22, 0.65, 0.25, 1] }} />
    </div>
  </div>
}

export function StorageReadout({ session, showAvailable = false }: { session: Session | null; showAvailable?: boolean }) {
  const stats = session?.stats
  return <div className="readout">
    <div className="state-counts">
      <div><span><i className="dot active" />Active</span><strong>{stats ? <AnimatedNumber value={stats.active_sessions} decimals={0} fromZero={false} /> : '—'}</strong></div>
      <div><span><i className="dot dormant" />Dormant</span><strong>{stats ? <AnimatedNumber value={stats.dormant_sessions} decimals={0} fromZero={false} /> : '—'}</strong></div>
    </div>
    {session && stats && <div className="storage-readout">
      <BudgetMeter label="Active index" value={stats.active_index_bytes} limit={session.options.active_bytes} />
      <BudgetMeter label="Total SQLite" value={stats.total_sqlite_bytes} limit={session.options.total_bytes} />
      {showAvailable && <p className="free-storage"><strong>{bytes(Math.max(0, session.options.total_bytes - stats.total_sqlite_bytes))}</strong> available within the SQLite budget</p>}
    </div>}
  </div>
}

export function SearchReadout({ result }: { result: SearchResult }) {
  return <dl className="search-metrics">
    <div><dt>Search request</dt><dd>{result.requestMs.toFixed(1)} ms</dd></div>
    <div><dt>Regeneration</dt><dd>{(result.regeneration_seconds * 1000).toFixed(1)} ms</dd></div>
    <div><dt>Vectors regenerated</dt><dd>{result.regeneration_count}</dd></div>
  </dl>
}

export function EventLog({ events, session, onSelect, limit = 12 }: {
  events: MemoryEvent[]; session: Session | null; onSelect: (id: string) => void; limit?: number
}) {
  const reduced = useReducedMotion()
  const [visible, setVisible] = useState(limit)
  const ids = new Set(session?.memories.map((memory) => memory.id))
  const recent = events.slice(-visible)
  if (!events.length) return <p className="muted">Engine events will appear here.</p>
  return <div className="timeline-list">
    {events.length > visible && <button className="quiet" onClick={() => setVisible((value) => value + 30)}>Show earlier events</button>}
    <ol>{recent.map((event, index) => (
      <motion.li key={events.length - recent.length + index} data-event={event.type}
        initial={reduced ? false : { opacity: .45, x: -5 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: .35 }}>
        <time dateTime={event.time} title={event.time}>{clock.format(new Date(event.time))}</time>
        <details>
          <summary>{title(event.type)} {event.node_id && <code>{event.node_id.slice(0, 10)}</code>}</summary>
          <pre>{JSON.stringify(event.detail, null, 2)}</pre>
          {event.node_id && ids.has(event.node_id) && <button className="quiet" onClick={() => event.node_id && onSelect(event.node_id)}>Inspect memory</button>}
        </details>
      </motion.li>
    ))}</ol>
  </div>
}
