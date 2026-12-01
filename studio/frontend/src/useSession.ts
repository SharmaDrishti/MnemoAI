import { useEffect, useRef, useState } from 'react'
import { ApiError, defaults, exchange, keyedPost, pathFor, request } from './api'
import type { MemoryEvent, SavedInventory, SearchResult, Session, SessionOptions } from './api'

const savedKey = 'mnemostudio-session'
export const demoCue = "Where is the observatory's cerulean calibration notebook?"
export const demoMemories = [
  'The observatory’s cerulean calibration notebook is inside drawer seven of the instrument cabinet.',
  'The bakery packs its rosemary focaccia in paper bags beside the checkout counter.',
  'The bicycle workshop ordered new rubber tires and a replacement chain for Friday.',
]
export const demoOptions: SessionOptions = {
  ...defaults, active_bytes: 1_700, compact_dormant: true, reinforcement: true, persistent: false,
}
type Receipt = { id: string; status: 'created' | 'already_exists' | 'confirmed' }
type Demo = { step: number; target?: string; message: string }

function note(failure: unknown) {
  return failure instanceof Error ? failure.message : 'The operation failed.'
}

export function useSession() {
  const [session, setSession] = useState<Session | null>(null)
  const [events, setEvents] = useState<MemoryEvent[]>([])
  const [result, setResult] = useState<SearchResult | null>(null)
  const [confirmed, setConfirmed] = useState<string[]>([])
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [warning, setWarning] = useState('')
  const [demo, setDemo] = useState<Demo | null>(null)
  const [inventory, setInventory] = useState<SavedInventory | null>(null)
  const pending = useRef(false)

  async function act(label: string, action: () => Promise<void>) {
    if (pending.current) return
    pending.current = true
    setBusy(label)
    setError('')
    setNotice('')
    setWarning('')
    try { await action() }
    catch (failure) { setError(note(failure)) }
    finally {
      pending.current = false
      setBusy('')
    }
  }

  function clearSearch() {
    setResult(null)
    setConfirmed([])
  }

  function select(state: Session | null) {
    if (state) sessionStorage.setItem(savedKey, state.session_id)
    else sessionStorage.removeItem(savedKey)
    setSession(state)
    setEvents([])
    clearSearch()
    setDemo(null)
  }

  async function catalog() {
    try { setInventory(await request<SavedInventory>('/sessions')) }
    catch (failure) { setWarning('Saved sessions could not refresh. ' + note(failure)) }
  }

  async function readState(id: string) {
    return request<Session>(pathFor(id) + '?include_history=true')
  }

  async function sync(id: string, committed = false) {
    try {
      const state = await readState(id)
      setSession(state)
      try {
        const history = await exchange<{ events: MemoryEvent[] }>(pathFor(id) + '/events')
        if (history.headers.get('State-Version') !== state.history?.state_version) {
          throw new Error('The session changed during refresh. Refresh again to reconcile the timeline.')
        }
        setEvents(history.data.events)
        return { state, history: history.data.events }
      } catch (failure) {
        setEvents([])
        setWarning('Memory state refreshed. The event timeline could not refresh. ' + note(failure))
        return { state }
      }
    } catch (failure) {
      if (committed) {
        setSession((current) => current?.session_id === id ? { ...current, history: undefined } : current)
        setWarning('The operation succeeded. Session state could not refresh. Use Refresh to reconcile it.')
        return
      }
      if (failure instanceof ApiError && failure.status === 404) {
        select(null)
        throw new Error('This session is no longer available. Reopen a saved session or create a new one.')
      }
      throw failure
    }
  }

  useEffect(() => {
    const id = sessionStorage.getItem(savedKey)
    void act(id ? 'Restoring session…' : 'Checking saved sessions…', async () => {
      await catalog()
      if (id) await sync(id)
    })
    // Restore once. User actions are serialized by act().
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function close(id: string) {
    try { await request(pathFor(id) + '/close', 'POST') }
    catch (failure) {
      if (!(failure instanceof ApiError && failure.status === 404)) throw failure
    }
  }

  async function switchTo(state: Session) {
    const previous = session?.session_id ?? sessionStorage.getItem(savedKey)
    select(state)
    if (previous && previous !== state.session_id) {
      try { await close(previous) }
      catch (failure) { setWarning('The new session opened. The previous session could not close. ' + note(failure)) }
    }
    return sync(state.session_id, true)
  }

  async function create(options: SessionOptions) {
    const state = await request<Session>('/sessions', 'POST', options)
    await switchTo({ ...state, persistent: options.persistent ?? Boolean(inventory?.registry_byte_limit) })
    await catalog()
  }

  async function addRequest(id: string, text: string, metadata: object) {
    return keyedPost<Receipt>(pathFor(id) + '/memories', { text: text.trim(), metadata })
  }

  async function searchRequest(id: string, query: string) {
    const started = performance.now()
    const { data, headers } = await exchange<Omit<SearchResult, 'requestMs'>>(pathFor(id) + '/search', 'POST', { query })
    const measured = { ...data, receipt: headers.get('Search-Receipt') ?? undefined, requestMs: performance.now() - started }
    setResult(measured)
    setConfirmed([])
    return measured
  }

  async function confirmRequest(id: string, memoryId: string, receipt: string | undefined) {
    if (!receipt) throw new Error('Run a fresh search before confirming useful recall.')
    await keyedPost<Receipt>(pathFor(id) + '/memories/' + encodeURIComponent(memoryId) + '/confirm-use',
      undefined, { 'Search-Receipt': receipt })
    setConfirmed((previous) => [...previous, memoryId])
  }

  async function versioned(path: string, method: string, success: string) {
    if (!session?.history) return
    const id = session.session_id
    try {
      await request(pathFor(id) + path, method, undefined, { 'If-State-Version': session.history.state_version })
    } catch (failure) {
      let refreshed = false
      try { refreshed = Boolean(await sync(id)) }
      catch { setSession((current) => current ? { ...current, history: undefined } : current) }
      if (failure instanceof ApiError && failure.code === 'stale_state_version') {
        clearSearch()
        throw new Error(refreshed ? 'The session changed. Review the refreshed state before trying again.'
          : 'The session changed. Refresh before trying again.')
      }
      throw failure
    }
    clearSearch()
    setNotice(success)
    await sync(id, true)
  }

  return {
    session, events, result, confirmed, busy, error, notice, warning, demo, inventory,
    canRetryRestore: !session && Boolean(sessionStorage.getItem(savedKey)),
    retryRestore: () => {
      const id = sessionStorage.getItem(savedKey)
      if (id) return act('Restoring session…', async () => { await sync(id) })
    },
    create: (options: SessionOptions) => act('Creating session. The local model may need to load…', async () => {
      await create(options)
      setNotice(options.persistent ? 'Saved session created.' : 'Temporary session created.')
    }),
    open: (id: string) => act('Opening saved session…', async () => {
      await switchTo(await readState(id))
      setNotice('Saved session opened.')
    }),
    remove: (id: string) => act('Deleting saved session…', async () => {
      await request(pathFor(id), 'DELETE')
      if (id === session?.session_id) select(null)
      setNotice('Saved session deleted.')
      await catalog()
    }),
    close: () => session && act('Closing session…', async () => {
      await close(session.session_id)
      select(null)
      setNotice(session.persistent ? 'Session closed. Your memories are saved.' : 'Temporary session closed.')
    }),
    refresh: () => act('Refreshing session…', async () => {
      if (session) {
        const refreshed = await sync(session.session_id)
        if (refreshed?.state.history?.state_version !== session.history?.state_version) clearSearch()
      }
      await catalog()
    }),
    add: (text: string, metadata: object) => session && act('Embedding and storing memory…', async () => {
      const id = session.session_id
      const output = await addRequest(id, text, metadata)
      setNotice(output.status === 'already_exists' ? 'Already stored' : 'Memory saved')
      if (output.status === 'created') clearSearch()
      await sync(id, true)
    }),
    search: (query: string) => session && act('Searching retained memories…', async () => {
      clearSearch()
      await searchRequest(session.session_id, query)
      await sync(session.session_id, true)
    }),
    confirm: (memoryId: string) => session && act('Confirming useful recall…', async () => {
      await confirmRequest(session.session_id, memoryId, result?.receipt)
      setNotice('Useful recall confirmed.')
      await sync(session.session_id, true)
    }),
    undo: () => act('Undoing the last change…', () => versioned('/history/undo', 'POST', 'Change undone.')),
    redo: () => act('Restoring the last change…', () => versioned('/history/redo', 'POST', 'Change restored.')),
    deleteMemory: (id: string, reversible: boolean) => act('Deleting memory…', () =>
      versioned('/memories/' + encodeURIComponent(id) + '?reversible=' + reversible, 'DELETE', 'Memory deleted.')),
    startDemo: () => act('Preparing a session for the guided demo…', async () => {
      if (session || sessionStorage.getItem(savedKey)) throw new Error('Close the current session before starting the demo.')
      await create(demoOptions)
      setDemo({ step: 0, message: 'Session created with a 1,700 byte active embedding budget.' })
    }),
    advanceDemo: () => session && demo && act('Running the next demo step…', async () => {
      const id = session.session_id
      const { step, target } = demo
      if (step < demoMemories.length) {
        const output = await addRequest(id, demoMemories[step], { source: 'guided demo', sample: step + 1 })
        const focus = target ?? output.id
        const refreshed = await sync(id, true)
        const actual = refreshed?.state.memories.find((memory) => memory.id === focus)
        setDemo({ step: step + 1, target: focus,
          message: actual ? `Memory stored. The notebook memory is ${actual.status}.`
            : refreshed ? 'The notebook memory is no longer retained.' : 'Memory stored. Refresh to check the current tier.' })
      } else if (step === 3) {
        const output = await searchRequest(id, demoCue)
        const refreshed = await sync(id, true)
        const recovered = refreshed?.history?.slice(events.length).some((event) => event.type === 'recovery' && event.node_id === target)
        const found = output.results.some((entry) => entry.id === target)
        setDemo({ step: found ? 4 : 5, target, message: recovered ? 'The engine recorded recovery of the notebook memory.'
          : found ? 'The notebook appeared in the returned source windows.'
            : 'This search did not return the notebook memory.' })
      } else if (step === 4 && target) {
        await confirmRequest(id, target, result?.receipt)
        const refreshed = await sync(id, true)
        const status = refreshed?.state.memories.find((memory) => memory.id === target)?.status
        setDemo({ step: 5, target, message: status ? `Useful recall confirmed. The notebook memory is ${status}.`
          : 'Useful recall confirmed. Check the inspector for its retained state.' })
      }
    }),
  }
}

export type Lab = ReturnType<typeof useSession>
