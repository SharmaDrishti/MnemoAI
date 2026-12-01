import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { bytes, pathFor, request, title } from './api'
import type { Memory, MemoryEvent, SearchResult, Session } from './api'
import { EventLog, SearchReadout, StorageReadout } from './Telemetry'
import { demoCue, demoMemories, demoOptions } from './useSession'

type Outcome = { session: Session; search: SearchResult; events: MemoryEvent[]; target: string }

export function StorageComparison() {
  const [query, setQuery] = useState(demoCue)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [pair, setPair] = useState<Outcome[]>([])
  const running = useRef(false)
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])

  async function compare(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const question = query.trim()
    if (running.current || !question) return
    running.current = true
    setPending(true)
    setPair([])
    setError('')
    const paths: string[] = []
    try {
      const outcomes: Outcome[] = []
      for (const compact of [false, true]) {
        if (!mounted.current) return
        const initial = await request<Session>('/sessions', 'POST', { ...demoOptions, compact_dormant: compact })
        const path = pathFor(initial.session_id)
        paths.push(path)
        let target = ''
        for (const [index, text] of demoMemories.entries()) {
          if (!mounted.current) return
          const memory = await request<Memory>(path + '/memories', 'POST', { text, metadata: { sample: index + 1 } })
          if (index === 0) target = memory.id
        }
        if (!mounted.current) return
        const started = performance.now()
        const output = await request<Omit<SearchResult, 'requestMs'>>(path + '/search', 'POST', { query: question })
        const search = { ...output, requestMs: performance.now() - started }
        const [session, history] = await Promise.all([
          request<Session>(path), request<{ events: MemoryEvent[] }>(path + '/events'),
        ])
        outcomes.push({ session, search, events: history.events, target })
      }
      if (mounted.current) setPair(outcomes)
    } catch (failure) {
      if (mounted.current) setError(failure instanceof Error ? failure.message : 'The comparison could not finish.')
    } finally {
      const closed = await Promise.allSettled(paths.map((path) => request(path, 'DELETE')))
      if (mounted.current && closed.some((result) => result.status === 'rejected')) {
        setError((previous) => [previous, 'A temporary session could not be closed. Restart the local backend to clear it.'].filter(Boolean).join(' '))
      }
      running.current = false
      if (mounted.current) setPending(false)
    }
  }

  return <section className="live-compare">
    <header><p className="eyebrow">Two live MnemoCore sessions</p><h2>Keep the text. Compare the vectors.</h2>
      <p>Both stores use the same three fictional notes, budgets, policy and query. Compact mode alone releases vectors for dormant records. The temporary stores close when the comparison finishes.</p>
    </header>
    <details><summary>Read the three input notes</summary><ol>{demoMemories.map((text) => <li key={text}>{text}</li>)}</ol></details>
    <form onSubmit={(event) => void compare(event)}>
      <label>Question for both stores<input value={query} onChange={(event) => setQuery(event.target.value)} disabled={pending} required /></label>
      <button className="primary" disabled={pending || !query.trim()}>Run both stores</button>
    </form>
    {pending && <p role="status">Comparing both stores with the local model…</p>}
    {error && <p className="error" role="alert">{error}</p>}
    {pair.length === 2 && <>
      <p className="muted">Live demonstration on the local engine. Request timings include the browser round trip and may vary between runs.</p>
      <div className="compare-panes">{pair.map(({ session, search, events, target }) => {
        const notebook = session.memories.find(({ id }) => id === target)
        const recovered = events.some(({ type, node_id }) => type === 'recovery' && node_id === target)
        const returned = search.results.some(({ id }) => id === target)
        return <article key={session.session_id}>
          <h3>{session.options.compact_dormant ? 'Compact' : 'Noncompact'}</h3>
          <p>Notebook · {notebook ? title(notebook.status) : 'No longer retained'} · {returned ? 'Returned' : 'Not returned'}. {recovered ? 'Recovery recorded.' : ''}</p>
          <StorageReadout session={session} showAvailable />
          <p>Stored embeddings · {bytes(session.stats.embedding_bytes)}</p>
          <SearchReadout result={search} />
          <details><summary>Returned source windows · {search.results.length}</summary>
            {search.results.map((result, index) => <div key={result.id + index} className="compare-window">
              <p>{result.text}</p>
              <details><summary>Source spans</summary><pre>{JSON.stringify(result.source_spans, null, 2)}</pre></details>
            </div>)}
          </details>
          <details><summary>Engine events · {events.length}</summary><EventLog events={events} session={session} onSelect={(id) => {
            const source = document.getElementById(session.session_id + id)
            const section = source?.closest('details')
            if (section) section.open = true
            source?.focus()
          }} /></details>
          <details open><summary>Retained source text</summary>
            {session.memories.map((memory) => <p tabIndex={-1} key={memory.id} id={session.session_id + memory.id}>{memory.text}</p>)}
          </details>
        </article>
      })}</div>
    </>}
  </section>
}
