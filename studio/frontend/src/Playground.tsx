import { TextLines, TextReveal } from './Design'
import { useEffect, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import { motion, useReducedMotion } from 'motion/react'
import { bytes, defaults, title } from './api'
import type { SessionOptions } from './api'
import type { Lab } from './useSession'
import MemoryScene from './MemoryScene'
import { CompactIllustration } from './MemoryExplainer'
import { StorageComparison } from './StorageComparison'
import { RecoveryDemo } from './RecoveryDemo'
import { GuideTrace } from './GuideTrace'
import { EventLog, SearchReadout, StorageReadout } from './Telemetry'

const switches = [
  ['compact_dormant', 'Compact dormant storage', 'Release dormant vectors while keeping the underlying text.'],
  ['reversible', 'Reversible forgetting', 'Keep demoted text available when the total budget permits.'],
  ['recovery', 'Dormant recovery', 'Look for dormant candidates when active results are insufficient.'],
  ['decay', 'Experimental decay', 'Reduce a memory’s accessibility as time passes.'],
  ['reinforcement', 'Experimental reinforcement', 'Strengthen access after confirmed use.'],
] as const

const guideSteps = [
  ['Store the notebook memory', 'MnemoAI keeps the original text and creates an embedding, a set of numbers it uses to compare meaning.'],
  ['Add a second memory', 'We chose a small active budget. Watch the status of the notebook as another embedding arrives.'],
  ['Add a third memory', 'An active memory can become dormant under pressure. Compact storage keeps its original text when the total budget lets it.'],
  ['Search for the notebook', 'A search looks for stored text. If it checks dormancy and finds a candidate, it can recreate the missing embedding.'],
  ['Confirm useful recall', 'Confirm that the notebook helped. The engine can reactivate it if the budget allows.'],
]

export function Playground({ lab }: { lab: Lab }) {
  const [options, setOptions] = useState(() => {
    // The server also reports engine-only settings. Send only accepted fields.
    const current = lab.session?.options
    return current ? Object.fromEntries(Object.keys(defaults).map((key) => [key, current[key as keyof SessionOptions]])) as unknown as SessionOptions : defaults
  })
  const [view, setView] = useState<'guided' | 'advanced' | 'compare' | 'recovery'>(() => {
    const hash = window.location.hash
    if (hash === '#playground/recovery') return 'recovery'
    return hash === '#playground/advanced' || (lab.session && !lab.demo && hash !== '#playground/demo')
      ? 'advanced' : 'guided'
  })
  const [mode, setMode] = useState<'store' | 'search'>('store')
  const reduced = useReducedMotion()
  const [text, setText] = useState('')
  const [metadata, setMetadata] = useState('')
  const [query, setQuery] = useState('')
  const [formError, setFormError] = useState('')
  const [prompt, setPrompt] = useState<'replace' | 'close' | { id: string; name: string; type: 'delete-session' | 'delete-memory' | 'open-session' } | null>(null)
  const [persistent, setPersistent] = useState(false)
  const [sessionName, setSessionName] = useState('')
  const [selected, setSelected] = useState<string | null>(null)
  const busy = Boolean(lab.busy)
  const demoRunning = lab.demo !== null && lab.demo.step < 5
  const disabled = busy || !lab.session || demoRunning
  const retrieved = useMemo(() => new Set(lab.result?.results.map((record) => record.id)), [lab.result])
  const latestEvent = lab.events.at(-1)
  const guideStep = lab.demo ? guideSteps[lab.demo.step] : undefined
  const focused = lab.session?.memories.find((memory) => memory.id === selected)
  const retained = new Set(lab.session?.memories.map(({ id }) => id))

  useEffect(() => {
    let frame = 0
    const showDemo = () => {
      if (window.location.hash === '#playground/advanced') setView('advanced')
      if (window.location.hash === '#playground/recovery') setView('recovery')
      if (window.location.hash === '#playground/demo') {
        setView('guided')
        window.cancelAnimationFrame(frame)
        frame = window.requestAnimationFrame(() => {
          const demo = document.getElementById('playground-demo')
          demo?.focus({ preventScroll: true })
          demo?.scrollIntoView({ block: 'start' })
        })
      }
    }
    showDemo()
    window.addEventListener('hashchange', showDemo)
    return () => { window.removeEventListener('hashchange', showDemo); window.cancelAnimationFrame(frame) }
  }, [])

  function setOption<K extends keyof SessionOptions>(key: K, value: SessionOptions[K]) {
    setOptions((previous) => ({ ...previous, [key]: value }))
  }

  function createOptions(): SessionOptions {
    return { ...options, duplicate_policy: 'reuse', persistent,
      compact_history: persistent && options.compact_history ? true : undefined,
      name: persistent ? sessionName.trim() || undefined : undefined }
  }

  function store(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setFormError('')
    try {
      const data: unknown = metadata.trim() ? JSON.parse(metadata) : {}
      if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error()
      void lab.add(text, data)
    } catch {
      setFormError('Metadata must be a valid JSON object.')
    }
  }

  return (
    <main className="instrument-page playground-page">
      <header className="workspace-heading">
        <div><p className="eyebrow">MnemoCore · Live memory lab</p><h1><TextLines lines={['Playground']} /></h1>
          <TextReveal>Set a budget, introduce a memory, and watch the engine respond.</TextReveal></div>
        <a className="button quiet" href="#studio">View Memory Studio</a>
      </header>

      <div className="mode-switch segmented" role="group" aria-label="Playground experience">
        <button aria-pressed={view === 'guided'} onClick={() => setView('guided')}>Guided</button>
        <button aria-pressed={view === 'compare'} onClick={() => setView('compare')}>Compare storage</button>
        <button aria-pressed={view === 'recovery'} onClick={() => setView('recovery')}>Memory recovery</button>
        <button aria-pressed={view === 'advanced'} onClick={() => setView('advanced')}>Advanced</button>
      </div>
      {prompt && <div className="confirmation" role="group" aria-label="Confirm session reset">
            <p>{typeof prompt === 'object' ? (prompt.type === 'open-session' ? `Open “${prompt.name}” and close the current temporary session?`
              : prompt.type === 'delete-session' ? `Delete saved session “${prompt.name}” and its contents?`
              : `Delete “${prompt.name}”? ${lab.session?.options.history_max_operations ? 'The deletion can be undone while its history is retained.' : 'This scope has no undo history.'}`)
            : lab.session?.persistent ? 'The current session will remain saved.'
            : 'Closing this temporary session discards its memories.'}</p>
            <div className="actions">
              <button type="button" className="quiet" onClick={() => setPrompt(null)}>Cancel</button>
              <button type="button" className="primary" onClick={() => {
                const action = prompt
                setPrompt(null)
                if (action === 'close') void lab.close()
                else if (action === 'replace') void lab.create(createOptions())
                else if (action.type === 'open-session') void lab.open(action.id)
                else if (action.type === 'delete-session') void lab.remove(action.id)
                else void lab.deleteMemory(action.id, Boolean(lab.session?.options.history_max_operations))
              }} disabled={busy}>{typeof prompt === 'object' ? (prompt.type === 'open-session' ? 'Open saved session' : 'Delete')
                : prompt === 'replace' ? 'Create new session' : 'Close session'}</button>
            </div>
          </div>}

      {view === 'recovery' ? <RecoveryDemo lab={lab} /> : view === 'compare' ? <StorageComparison /> : <div className="lab-grid" data-view={view}>
        {view === 'guided' && <motion.section id="playground-demo" className="guide-panel" tabIndex={-1}
          initial={reduced ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
          <p className="eyebrow">Real engine · Fictional inputs</p>
          <h2><TextLines lines={['Follow a memory.']} /></h2>
          <TextReveal>See what happens to a stored note when space runs low.</TextReveal>
          <GuideTrace lab={lab} />
          <details className="guide-explanation"><summary>How does compact memory work?</summary>
            <p><strong>Noncompact</strong> keeps the original text and its searchable numbers while dormant.</p>
            <p><strong>Compact</strong> keeps the text and can rebuild the numbers later. That is the mode used here.</p>
          </details>
          <details className="guide-illustration"><summary>Try the storage illustration</summary><CompactIllustration /></details>
          {lab.demo ? <>
            <motion.div key={lab.demo.step} className="guide-step" data-phase={lab.demo.step} initial={reduced ? false : { opacity: .25, y: 10 }} animate={{ opacity: 1, y: 0 }}>
              {guideStep && <p>{guideStep[1]}</p>}
              <p className="demo-message operation-signal" role="status">{lab.demo.message}</p>
              {guideStep && <button className="primary" disabled={busy} onClick={() => void lab.advanceDemo()}>
                {guideStep[0]}
              </button>}
            </motion.div>
            {lab.result && <details className="guide-results"><summary>Source windows · {lab.result.results.length}</summary>
              {lab.result.results.map((entry, index) => <p className="memory-text" key={entry.id + index}>{entry.text}</p>)}
            </details>}
          </> : <>
            {lab.session && <p className="muted">Close your active session to start a separate guided session.</p>}
            <button className="primary" disabled={busy || Boolean(lab.session)} onClick={() => void lab.startDemo()}>Start demonstration</button>
          </>}
          {lab.session && <button className="quiet" disabled={busy} onClick={() => setPrompt('close')}>Close session</button>}
        </motion.section>}
        <aside className="live-workspace" aria-label="Live memory telemetry">
          <div className="rail-heading"><h2>Live memory</h2><a href="#studio">Full studio</a></div>
          <div className="operation-channel" aria-live="polite">
            {lab.busy ? <motion.p key={lab.busy} className="operation-signal" data-kind="pending"
              initial={reduced ? false : { opacity: .45 }} animate={{ opacity: 1 }}>{lab.busy}</motion.p>
              : lab.result || latestEvent ? <motion.div className="operation-signal"
                key={lab.events.length + ':' + (lab.result?.requestMs ?? 'event')}
                data-kind={latestEvent?.type}
                initial={reduced ? false : { opacity: .35, y: 5 }} animate={{ opacity: 1, y: 0 }}>
                  {lab.result && <p>{lab.result.results.length} source windows returned{lab.result.fallback ? ' · Dormant lookup attempted' : ''}</p>}
                  {latestEvent && <p>Latest event · {title(latestEvent.type)}</p>}
                </motion.div>
                : <p className="operation-signal muted">Engine responses appear here.</p>}
          </div>
          <div className="playground-field">
            <MemoryScene key={lab.session?.session_id ?? 'empty'} memories={lab.session?.memories ?? []} events={lab.events}
              selected={selected} onSelect={setSelected} retrieved={retrieved} />
            <label className="rail-picker">Inspect a memory
              <select value={focused?.id ?? ''} disabled={!lab.session?.memories.length}
                onChange={(event) => setSelected(event.target.value || null)}>
                <option value="">Choose a retained record</option>
                {lab.session?.memories.map((memory) => <option key={memory.id} value={memory.id}>{memory.text.slice(0, 55)}</option>)}
              </select>
            </label>
            {focused && <details className="rail-memory" open><summary>{title(focused.status)} record</summary>
              <p className="memory-text">{focused.text}</p><pre>{JSON.stringify(focused.metadata, null, 2)}</pre>
              {view === 'advanced' && <button type="button" className="quiet" disabled={disabled || !lab.session?.history}
                onClick={() => setPrompt({ type: 'delete-memory', id: focused.id, name: focused.text.slice(0, 68) })}>Delete memory</button>}
            </details>}
          </div>
          <StorageReadout session={lab.session} showAvailable />
          {lab.result && <section className="rail-section"><h2>Latest request</h2><SearchReadout result={lab.result} />
            <p className="muted">Request time includes the round trip. Regeneration is timed by MnemoCore.</p>
          </section>}
          <details className="rail-section" open>
            <summary>Lifecycle timeline · {lab.events.length} events</summary>
            <EventLog key={lab.session?.session_id} events={lab.events} session={lab.session} onSelect={setSelected} limit={6} />
          </details>
        </aside>
        <aside className="workspace-config" hidden={view !== 'advanced'}>
          <details open className="configuration">
            <summary>Saved sessions</summary>
            {lab.inventory?.registry_byte_limit === 0 && <p className="muted">Persistence is disabled. Set MNEMOAI_SESSION_DIR when starting FastAPI to save scopes across restarts.</p>}
            {lab.inventory?.sessions.length === 0 && Boolean(lab.inventory.registry_byte_limit) && <p className="muted">No saved sessions yet.</p>}
            {lab.inventory?.sessions.map((item) => <div key={item.session_id} className="actions">
              <button type="button" className="quiet" disabled={busy || lab.session?.session_id === item.session_id}
                onClick={() => {
                  if (lab.session && !lab.session.persistent) {
                    setPrompt({ type: 'open-session', id: item.session_id, name: item.name ?? item.session_id.slice(0, 8) })
                  } else void lab.open(item.session_id)
                }}>Open {item.name ?? item.session_id.slice(0, 8)}</button>
              <button type="button" className="quiet" disabled={busy} aria-label={`Delete ${item.name ?? item.session_id}`}
                onClick={() => setPrompt({ type: 'delete-session', id: item.session_id, name: item.name ?? item.session_id.slice(0, 8) })}>Delete</button>
            </div>)}
            <button type="button" className="quiet" disabled={busy} onClick={() => void lab.refresh()}>Refresh saved sessions</button>
          </details>
          <details className="configuration" open={!lab.session}>
          <summary>Session configuration</summary>
          <p className="muted">Budgets apply to new sessions. Use at least 524,288 bytes for workloads like the short-note example. Saved sessions remain available when closed.</p>
          {lab.session && <p className="session-summary">
            {bytes(lab.session.options.active_bytes)} active · {bytes(lab.session.options.total_bytes)} total · {lab.session.options.admission.toUpperCase()}
          </p>}
          <form onSubmit={(event) => {
            event.preventDefault()
            if (lab.session) setPrompt('replace')
            else void lab.create(createOptions())
          }}>
            <fieldset disabled={busy || prompt !== null || demoRunning}>
              <label><input type="checkbox" checked={persistent} disabled={!lab.inventory?.registry_byte_limit}
                onChange={(event) => setPersistent(event.target.checked)} /> Save across restarts</label>
              {persistent && <label>Session name<input value={sessionName} maxLength={128} onChange={(event) => setSessionName(event.target.value)} /></label>}
              {persistent && <label><input type="checkbox" checked={options.compact_history ?? false}
                onChange={(event) => setOption('compact_history', event.target.checked)} /> Use less disk space for undo history</label>}
              <label title="Maximum space allowed for vectors in the active index.">Active embedding budget (bytes)
                <input type="number" min={1} max={32_000_000} step={1} required value={Number.isNaN(options.active_bytes) ? '' : options.active_bytes}
                  onChange={(event) => setOption('active_bytes', event.target.valueAsNumber)} />
                <input type="range" aria-label="Adjust active embedding budget up to 500,000 bytes" min={1_700} max={500_000} step={100}
                  value={Math.max(1_700, Math.min(500_000, options.active_bytes || 1_700))}
                  onChange={(event) => setOption('active_bytes', event.target.valueAsNumber)} />
              </label>
              <label title="Maximum database size for retained text, vectors and indexes.">Total SQLite budget (bytes)
                <input type="number" min={1} max={32_000_000} step={1} required value={Number.isNaN(options.total_bytes) ? '' : options.total_bytes}
                  onChange={(event) => setOption('total_bytes', event.target.valueAsNumber)} />
                <input type="range" aria-label="Adjust total SQLite budget up to 4,000,000 bytes" min={200_000} max={4_000_000} step={10_000}
                  value={Math.max(200_000, Math.min(4_000_000, options.total_bytes || 200_000))}
                  onChange={(event) => setOption('total_bytes', event.target.valueAsNumber)} />
              </label>
              <label title="How the engine chooses which memories get active space. FIFO favors newer additions, LRU favors recent use, LFU favors frequent use, probation requires additional evidence of use, and adaptive also considers content and memory strength.">Admission policy
                <select value={options.admission} onChange={(event) => setOption('admission', event.target.value as SessionOptions['admission'])}>
                  <option value="fifo">FIFO</option><option value="lru">LRU</option><option value="lfu">LFU</option>
                  <option value="probation">Probation</option><option value="adaptive">Adaptive (experimental)</option>
                </select>
              </label>
              <label title="How the engine picks a record to permanently remove when the total budget is full. FIFO removes older records first. Storage strength prioritizes stronger records.">Archive policy
                <select value={options.archive_policy} onChange={(event) => setOption('archive_policy', event.target.value as SessionOptions['archive_policy'])}>
                  <option value="fifo">FIFO</option><option value="strength">Storage strength</option>
                </select>
              </label>
              <details className="advanced"><summary>Recovery and mechanisms</summary><div className="switches">
                {switches.map(([key, name, help]) => <label key={key} title={help}>
                  <input type="checkbox" checked={options[key]} onChange={(event) => setOption(key, event.target.checked)} /><span>{name}<small>{help}</small></span>
                </label>)}
              </div></details>
              <div className="actions">
                <button className="primary" type="submit">{lab.session ? 'Create another session' : 'Create session'}</button>
                {lab.session && <button className="quiet" type="button" onClick={() => setPrompt('close')}>Close session</button>}
              </div>
            </fieldset>
          </form>
          {demoRunning && <button className="quiet" disabled={busy} onClick={() => setPrompt('close')}>Close demo session</button>}
          </details>
        </aside>

        <div className="operations" hidden={view !== 'advanced'}>
          {lab.session && <div className="actions" aria-label="Memory history">
            <span>{lab.session.persistent ? 'Saved session' : 'Temporary session'}</span>
            {lab.session.compact_history && <small>Smaller undo history enabled</small>}
            <button type="button" className="quiet" disabled={disabled || !lab.session.history?.can_undo}
              onClick={() => void lab.undo()}>Undo</button>
            <button type="button" className="quiet" disabled={disabled || !lab.session.history?.can_redo}
              onClick={() => void lab.redo()}>Redo</button>
            {lab.session.history?.history_byte_limit ? <small>History {bytes(lab.session.history.history_bytes)} / {bytes(lab.session.history.history_byte_limit)}</small>
              : !lab.session.options.history_max_operations && <small>Undo history is disabled for this scope.</small>}
          </div>}
          <div className="console-tabs" role="group" aria-label="Console operation">
            <button aria-pressed={mode === 'store'} onClick={() => setMode('store')}>Store memory</button>
            <button aria-pressed={mode === 'search'} onClick={() => setMode('search')}>Semantic search</button>
          </div>
          <motion.section className="operation" hidden={mode !== 'store'}
            animate={{ opacity: mode === 'store' ? 1 : 0, y: !reduced && mode !== 'store' ? 6 : 0 }} transition={{ duration: reduced ? 0 : 0.25 }}>
            <h2>Store information</h2>
            {!lab.session && <p className="muted">Create a session to use the playground.</p>}
            {demoRunning && <p className="muted">Finish the guided steps to run your own operations.</p>}
            <form onSubmit={store}>
              <fieldset disabled={disabled}>
                <label>Memory text<textarea rows={4} value={text} required placeholder="A note, preference, or fact to remember"
                  onChange={(event) => setText(event.target.value)} /></label>
                <label>Metadata (optional JSON)<input value={metadata} placeholder='{"source":"notes"}'
                  onChange={(event) => setMetadata(event.target.value)} /></label>
                {formError && <p className="error" role="alert">{formError}</p>}
                <button className="primary" type="submit" disabled={!text.trim()}>Store memory</button>
              </fieldset>
            </form>
          </motion.section>
          <section className="operation search-console">
            <h2 hidden={mode !== 'search'}>Semantic search</h2>
            {mode === 'search' && <p className="muted">Search returns matching windows of stored text.</p>}
            <motion.form hidden={mode !== 'search'} onSubmit={(event) => { event.preventDefault(); void lab.search(query) }}
              animate={{ opacity: mode === 'search' ? 1 : 0, y: !reduced && mode !== 'search' ? 6 : 0 }} transition={{ duration: reduced ? 0 : 0.25 }}>
              <fieldset disabled={disabled} className="search-row">
                <label>Query<input value={query} required placeholder="What do you want to recall?"
                  onChange={(event) => setQuery(event.target.value)} /></label>
                <button className="primary" type="submit" disabled={!query.trim()}>Search</button>
              </fieldset>
            </motion.form>
            {lab.result && <>
              <h2>Retrieved source windows</h2>
              {lab.result.fallback && <p>Dormant search attempted{lab.result.fallback_reasons.length
                ? ': ' + lab.result.fallback_reasons.map(title).join(', ') : '.'}</p>}
              {!lab.result.results.length && <p className="muted">The engine returned no memory windows.</p>}
              <ol className="results">{lab.result.results.map((result, index) => (
                <motion.li key={result.id + ':' + index} initial={reduced ? false : { opacity: .25, y: 7 }} animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: reduced ? 0 : .34, delay: reduced ? 0 : index * .055 }}>
                  <div className="result-header"><strong>Window {index + 1}</strong><code>{result.id.slice(0, 12)}</code></div>
                  <p className="muted">{lab.session?.memories.find((memory) => memory.id === result.id)?.status === 'dormant'
                    ? 'Dormant source' : retained.has(result.id) ? 'Active source' : 'Source no longer listed'}
                    {lab.events.some((event) => event.type === 'recovery' && event.node_id === result.id) && ' · Recovery recorded in timeline'}</p>
                  {retained.has(result.id) && <button className="quiet locate-result" aria-pressed={selected === result.id}
                    onClick={() => setSelected(result.id)}>Locate in memory field</button>}
                  <p className="memory-text">{result.text}</p>
                  <details><summary>Source spans and metadata</summary>
                    <pre>{JSON.stringify({ spans: result.source_spans, metadata: result.metadata }, null, 2)}</pre>
                  </details>
                  <button className="quiet" disabled={disabled || lab.confirmed.includes(result.id) || !retained.has(result.id)}
                    onClick={() => void lab.confirm(result.id)}>{lab.confirmed.includes(result.id) ? 'Use confirmed'
                    : retained.has(result.id) ? 'Confirm useful recall' : 'Memory no longer retained'}</button>
                </motion.li>
              ))}</ol>
            </>}
          </section>
        </div>

      </div>}
    </main>
  )
}
