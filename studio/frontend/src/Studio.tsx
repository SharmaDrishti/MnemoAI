import { TextLines, TextReveal } from './Design'
import { useMemo, useState } from 'react'
import { motion, useReducedMotion } from 'motion/react'
import MemoryScene from './MemoryScene'
import { title } from './api'
import { EventLog, StorageReadout } from './Telemetry'
import type { Lab } from './useSession'

const noMemories: [] = []

export function Studio({ lab }: { lab: Lab }) {
  const reduced = useReducedMotion()
  const [selected, select] = useState<string | null>(null)
  const [closePrompt, setClosePrompt] = useState(false)
  const [panel, setPanel] = useState<'inspect' | 'events' | null>('inspect')
  const memories = lab.session?.memories ?? noMemories
  const focus = memories.find((memory) => memory.id === selected)
  const retrieved = useMemo(() => new Set(lab.result?.results.map((record) => record.id)), [lab.result])
  const inspect = (id: string) => { select(id); setPanel('inspect') }

  return <main className="instrument-page">
    <header className="workspace-heading observation-heading">
      <div><p className="eyebrow">Live observation</p><h1><TextLines lines={['Memory Studio']} /></h1><TextReveal>Inspect the retained state of your MnemoCore session.</TextReveal></div>
      <div className="actions">
        <button className="quiet" disabled={!lab.session || Boolean(lab.busy)} onClick={() => void lab.refresh()}>Refresh</button>
        {lab.session && <button className="quiet" disabled={Boolean(lab.busy)} onClick={() => setClosePrompt(true)}>Close session</button>}
        <a className="button primary" href="#playground">Open Playground</a>
      </div>
    </header>
    {closePrompt && <div className="confirmation instrument-confirm" role="group" aria-label="Confirm session close">
      <p>{lab.session?.persistent ? 'Close the current view? Its memories will remain saved.' : 'Close this temporary session and discard its memories?'}</p>
      <button className="quiet" onClick={() => setClosePrompt(false)}>Cancel</button>
      <button className="primary" disabled={Boolean(lab.busy)} onClick={() => { setClosePrompt(false); void lab.close() }}>Close session</button>
    </div>}
    <div className="studio-stage">
      <MemoryScene key={lab.session?.session_id ?? 'empty'} memories={memories} events={lab.events}
        selected={selected} onSelect={inspect} retrieved={retrieved} empty={<>
          <span className="empty-cross" aria-hidden="true"><i /><i /><i /></span>
          <strong>Ready for a memory</strong>
          <span>{lab.session ? 'Store a memory to see it in the field.' : 'Begin with a guided demo or configure a session.'}</span>
          <div className="actions">
            {!lab.session && <a className="button primary" href="#playground/demo">Open guided demo</a>}
            <a className="button quiet" href="#playground/advanced">{lab.session ? 'Store a memory' : 'Configure session'}</a>
          </div>
        </>} />
      <details className="instrument-overlay budget-overlay" open>
        <summary>Storage telemetry</summary><StorageReadout session={lab.session} />
      </details>
      <div className="instrument-overlay inspection-overlay">
        <div className="overlay-tabs" role="group" aria-label="Studio overlays">
          <button aria-pressed={panel === 'inspect'} onClick={() => setPanel(panel === 'inspect' ? null : 'inspect')}>Inspector</button>
          <button aria-pressed={panel === 'events'} onClick={() => setPanel(panel === 'events' ? null : 'events')}>Events · {lab.events.length}</button>
        </div>
        {panel && <motion.div key={panel} className="overlay-content" initial={reduced ? false : { opacity: .45, y: 4 }}
          animate={{ opacity: 1, y: 0 }} transition={{ duration: .33 }}>
          {panel === 'events' ? <EventLog key={lab.session?.session_id} events={lab.events} session={lab.session} onSelect={inspect} /> : <>
            <label className="memory-picker">Retained memories
              <select value={focus?.id ?? ''} onChange={(event) => select(event.target.value || null)} disabled={!memories.length}>
                <option value="">{memories.length ? 'Choose a memory' : 'No retained memories'}</option>
                {memories.map((memory) => <option key={memory.id} value={memory.id}>{memory.text.slice(0, 72)}</option>)}
              </select>
            </label>
            {focus ? <motion.div key={focus.id} className="inspected-record" data-state={focus.status} initial={reduced ? false : { opacity: .4, y: 6 }} animate={{ opacity: 1, y: 0 }}>
              <div className="record-states"><span className="state-tag" data-state={focus.status}>{title(focus.status)} memory</span>
                {retrieved.has(focus.id) && <span className="state-tag" data-state="retrieved">Retrieved</span>}</div>
              <code className="memory-id" title={focus.id}>{focus.id}</code>
              <p className="memory-text">{focus.text}</p>
              <dl className="metrics">
                <div><dt>Accessibility</dt><dd>{focus.accessibility.toFixed(3)}</dd></div>
                <div><dt>Storage strength</dt><dd>{focus.storage_strength.toFixed(3)}</dd></div>
                <div><dt>Importance</dt><dd>{focus.importance.toFixed(3)}</dd></div>
                <div><dt>Recalls</dt><dd>{focus.recalls}</dd></div>
                <div><dt>Last activation</dt><dd>{focus.last_activation ? new Date(focus.last_activation).toLocaleString() : '—'}</dd></div>
              </dl>
              <details><summary>Metadata</summary><pre>{JSON.stringify(focus.metadata, null, 2)}</pre></details>
            </motion.div> : <p className="muted">Select a node or use the memory picker.</p>}
          </>}
        </motion.div>}
      </div>
      <ul className="legend studio-legend" aria-label="Node colors">
        {['Active', 'Dormant', 'Recovered', 'Reactivated', 'Retrieved'].map((name) => <li key={name}><i className={'dot ' + name.toLowerCase()} />{name}</li>)}
      </ul>
    </div>
  </main>
}
