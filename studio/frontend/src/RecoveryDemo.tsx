import { useRef, useState } from 'react'
import { exchange, keyedPost, pathFor, request, title } from './api'
import type { Memory, MemoryEvent, SearchResult, Session } from './api'
import type { Lab } from './useSession'

const question = 'What is my preferred drink?'
const notes = [
  { text: 'My preferred drink is mango tea.', metadata: { source: 'conversation:turn-01', actor: 'user' } },
  { text: 'My preferred drink is ginger tea.', metadata: { source: 'conversation:turn-02', actor: 'user' } },
  { text: 'My preferred drink is coffee.', metadata: { source: 'import:row-07', actor: 'faulty-import' } },
]
const tasks = [
  'Create a saved demo session', 'Store mango tea', 'Reversibly remove mango tea', 'Store the ginger-tea correction',
  'Reversibly remove ginger tea', 'Write the faulty coffee import', 'Search and inspect the incident',
  'Undo the next recorded step', 'Search after recovery', 'Reopen the saved session',
]
type Transition = { transition: string; state_version: string; affected_memory_ids: string[] }
type QueryObservation = { result: SearchResult['results'][number]; version: string; frames: number }
type Incident = { record: Memory; event: MemoryEvent; observation: QueryObservation; undoPlan: string[] }

function require(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message)
}

export function RecoveryDemo({ lab }: { lab: Lab }) {
  const [session, setSession] = useState<Session | null>(null)
  const [step, setStep] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [name, setName] = useState('')
  const [knownGood, setKnownGood] = useState<Memory | null>(null)
  const [incidentStart, setIncidentStart] = useState<Session['history']>()
  const [incident, setIncident] = useState<Incident | null>(null)
  const [repair, setRepair] = useState<Transition[]>([])
  const [restored, setRestored] = useState<QueryObservation | null>(null)
  const running = useRef(false)
  const hasPersistence = Boolean(lab.inventory?.registry_byte_limit)

  async function read(id: string) {
    return request<Session>(pathFor(id) + '?include_history=true')
  }

  async function search(id: string, expected: Memory): Promise<QueryObservation> {
    const { data, headers } = await exchange<SearchResult>(pathFor(id) + '/search', 'POST', { query: question, limit: 1 })
    const hit = data.results[0]
    const version = headers.get('State-Version')
    require(hit?.id === expected.id && hit.metadata.source === expected.metadata.source && hit.source_spans.length > 0 && version,
      'The engine did not return the expected sourced record.')
    const current = await read(id)
    require(current.history?.state_version === version, 'The saved demo changed while it was being inspected.')
    return { result: hit, version, frames: current.history.undo_count }
  }

  async function advance() {
    if (running.current || lab.busy) return
    running.current = true
    setBusy(true)
    setError('')
    let phase = step + 1
    try {
      if (step === 0) {
        const label = 'Drink recovery ' + crypto.randomUUID().slice(0, 8)
        const created = await request<Session>('/sessions', 'POST', {
          name: label, persistent: true, duplicate_policy: 'reuse',
          history_max_operations: 8, history_bytes: 6_400_000,
        })
        setName(label)
        setSession(created)
      } else {
        require(session, 'Create the isolated saved session first.')
        const id = session.session_id
        const path = pathFor(id)
        const current = await read(id)
        const revision = current.history?.state_version
        require(revision, 'Undo history is unavailable for this saved session.')
        const [record] = current.memories
        if (step === 1 || step === 3 || step === 5) {
          const input = notes[(step - 1) / 2]
          require(!record || (record.text === input.text && record.metadata.source === input.metadata.source),
            'Unexpected memory in the demo scope. Inspect the saved session before continuing.')
          const saved = await keyedPost<{ id: string }>(path + '/memories', input)
          if (step === 3) {
            const valid = await request<Memory>(path + '/memories/' + encodeURIComponent(saved.id))
            setKnownGood(valid)
          } else if (step === 5) {
            const staged = await read(id)
            require(staged.history?.can_undo, 'The import was stored, but no undo frame is available.')
            setIncidentStart(staged.history)
          }
        } else if (step === 2 || step === 4) {
          if (record) {
            require(record.text === notes[(step - 2) / 2].text, 'Unexpected memory in the demo scope.')
            await request(path + '/memories/' + encodeURIComponent(record.id) + '?reversible=true', 'DELETE',
              undefined, { 'If-State-Version': revision })
          }
        } else if (step === 6) {
          require(record?.text === notes[2].text && incidentStart, 'The faulty write is missing.')
          const observation = await search(id, record)
          const inspected = await request<Memory>(path + '/memories/' + encodeURIComponent(record.id))
          const lifecycle = await exchange<{ events: MemoryEvent[] }>(path + '/events')
          require(lifecycle.headers.get('State-Version') === observation.version, 'The event timeline is stale.')
          const event = lifecycle.data.events.find((item) => item.type === 'memory_creation' && item.node_id === record.id)
          require(event, 'No creation event matches the retrieved record.')
          const searches = observation.frames - incidentStart.undo_count
          require(searches >= 0 && searches <= 2, 'The scripted undo history changed. Inspect the saved scope.')
          setIncident({ record: inspected, event, observation,
            undoPlan: [...Array<string>(searches).fill('search'), 'add', 'delete'] })
        } else if (step === 7) {
          require(incident && knownGood && current.history?.can_undo, 'No recoverable incident is available.')
          const expectedVersion = repair.at(-1)?.state_version ?? incident.observation.version
          require(revision === expectedVersion, 'This scope changed after inspection. Review its current state first.')
          const expectedTransition = incident.undoPlan[repair.length]
          require(expectedTransition, 'The recovery steps have already been applied.')
          const change = await request<Transition>(path + '/history/undo', 'POST', undefined,
            { 'If-State-Version': expectedVersion })
          setRepair((previous) => [...previous, change])
          require(change.transition === expectedTransition &&
            (change.transition === 'search' || change.affected_memory_ids.includes(
              change.transition === 'add' ? incident.record.id : knownGood.id)),
          'An unexpected operation was at the top of the undo history.')
          if (change.transition !== 'delete') phase = step
        } else if (step === 8) {
          require(knownGood, 'The expected restored record was not recorded.')
          setRestored(await search(id, knownGood))
        } else if (step === 9) {
          require(knownGood && (!lab.session || lab.session.persistent || lab.session.session_id === id),
            'Close your temporary session first to avoid discarding it.')
          require(record?.id === knownGood.id && record.text === knownGood.text,
            'The saved session differs from the restored record.')
          await lab.open(id)
        }
        setStep(phase)
        if (step !== 9) {
          try { setSession(await read(id)) }
          catch { setError('The action completed. The saved scope will refresh before the next step.') }
        }
        return
      }
      setStep(phase)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The recovery action failed.')
    } finally {
      running.current = false
      setBusy(false)
    }
  }

  return <section className="live-compare" aria-label="Scripted memory recovery">
    <header><p className="eyebrow">Scripted incident · Saved MnemoCore session</p><h2>Trace a bad memory update</h2>
      <p>A fictional import replaces a valid preference. Inspect the returned source and its creation event, then use versioned undo to recover the previous record.</p></header>
    {!hasPersistence && <p role="status">Enable a durable backend with MNEMOAI_SESSION_DIR, then refresh saved sessions.</p>}
    {name && <p>Saved demo scope <strong>{name}</strong> · <code>{session?.session_id}</code></p>}
    {session?.memories.length ? <ul aria-label="Retained demo records">{session.memories.map((memory) => <li key={memory.id}>
      {memory.text} <small>{String(memory.metadata.source)}</small>
    </li>)}</ul> : null}
    {incident && <details open><summary>Incident evidence</summary>
      <p>{question} Returned: <strong>{incident.observation.result.text}</strong></p>
      <p>Source: <code>{String(incident.record.metadata.source)}</code> · Record <code>{incident.record.id}</code></p>
      <p>{title(incident.event.type)} at <time dateTime={incident.event.time}>{incident.event.time}</time></p>
      <pre>{JSON.stringify({ version: incident.observation.version, event: incident.event, spans: incident.observation.result.source_spans }, null, 2)}</pre>
    </details>}
    {repair.length > 0 && <ul aria-label="Committed undo operations">{repair.map((item) => <li key={item.state_version}>
      Undid {item.transition} · <code>{item.state_version}</code>
    </li>)}</ul>}
    {restored && <p role="status">Restored search returned <strong>{restored.result.text}</strong> from <code>{String(restored.result.metadata.source)}</code>.</p>}
    <div className="actions">
      {step < tasks.length && <button type="button" className="primary" disabled={busy || Boolean(lab.busy) || !hasPersistence}
        onClick={() => void advance()}>{busy ? 'Working…' : tasks[step]}</button>}
      {session && lab.session?.session_id === session.session_id && <a className="button quiet" href="#studio">Inspect in Memory Studio</a>}
    </div>
    {step === tasks.length && <p>After a backend restart, open this scope from Advanced → Saved sessions.</p>}
    {error && <p role="alert" className="error">{error}</p>}
  </section>
}
