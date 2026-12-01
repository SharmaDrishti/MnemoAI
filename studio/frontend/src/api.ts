export type Json = null | boolean | number | string | Json[] | { [key: string]: Json }

export interface SessionOptions {
  active_bytes: number
  total_bytes: number
  admission: 'fifo' | 'lru' | 'lfu' | 'probation' | 'adaptive'
  archive_policy: 'fifo' | 'strength'
  compact_dormant: boolean
  decay: boolean
  reinforcement: boolean
  reversible: boolean
  recovery: boolean
  duplicate_policy: 'allow' | 'reuse' | 'reject'
  history_max_operations: number
  history_bytes: number
  compact_history?: boolean
  persistent?: boolean
  name?: string
}

export const defaults: SessionOptions = {
  active_bytes: 250_000, total_bytes: 1_600_000, admission: 'fifo', archive_policy: 'fifo',
  compact_dormant: false, decay: false, reinforcement: false, reversible: true, recovery: true,
  duplicate_policy: 'reuse', history_max_operations: 8, history_bytes: 6_400_000,
}

export interface Memory {
  id: string
  text: string
  metadata: Record<string, Json>
  status: 'active' | 'dormant'
  accessibility: number
  storage_strength: number
  importance: number
  last_activation: string | null
  recalls: number
}

export interface MemoryEvent {
  time: string
  type: string
  node_id: string | null
  detail: Record<string, Json>
}

export interface HistoryStatus {
  state_version: string
  undo_count: number
  can_undo: boolean
  can_redo: boolean
  history_bytes: number
  history_byte_limit: number
}

export interface SavedScope { session_id: string; name: string | null }
export interface SavedInventory { sessions: SavedScope[]; registry_byte_limit: number }

export interface Session {
  session_id: string
  persistent?: boolean
  compact_history?: boolean
  history?: HistoryStatus
  options: SessionOptions
  memories: Memory[]
  stats: {
    active_index_bytes: number
    total_sqlite_bytes: number
    active_sessions: number
    dormant_sessions: number
    embedding_bytes: number
    event_count: number
  }
}

export interface SearchWindow {
  id: string
  text: string
  metadata: Record<string, Json>
  source_spans: Record<string, Json>[]
}

export interface SearchResult {
  results: SearchWindow[]
  fallback: boolean
  fallback_reasons: string[]
  regeneration_count: number
  regeneration_seconds: number
  requestMs: number
  receipt?: string
}

export class ApiError extends Error {
  constructor(public status: number, message: string, public code?: string) { super(message) }
}

export async function exchange<T>(path: string, method = 'GET', body?: object, headers: Record<string, string> = {}) {
  let response: Response
  try {
    response = await fetch('/api/v1' + path, {
      method,
      cache: 'no-store',
      headers: body === undefined ? headers : { ...headers, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new Error('The API could not be reached. Check that FastAPI and Vite are running.')
  }
  if (response.status === 204) return { data: undefined as T, headers: response.headers }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = data?.detail
    const message = typeof detail === 'string' ? detail
      : Array.isArray(detail) ? detail.map((item) => `${item.loc?.slice(1).join('.')}: ${item.msg}`).join(' · ')
      : `API request failed (HTTP ${response.status}). Check the FastAPI terminal.`
    throw new ApiError(response.status, message, data?.code)
  }
  if (data === null) throw new Error('The API returned an invalid response. Check the Vite proxy.')
  return { data: data as T, headers: response.headers }
}

export async function request<T>(path: string, method = 'GET', body?: object, headers?: Record<string, string>): Promise<T> {
  return (await exchange<T>(path, method, body, headers)).data
}

function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']'
  if (value !== null && typeof value === 'object') {
    const object = value as Record<string, unknown>
    return '{' + Object.keys(object).sort().map((key) => JSON.stringify(key) + ':' + canonical(object[key])).join(',') + '}'
  }
  return JSON.stringify(value)
}

export async function keyedPost<T>(path: string, body?: object, headers?: Record<string, string>) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical([path, body ?? null, headers ?? {}])))
  const signature = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
  const storageKey = 'mnemo-retry-' + signature
  const key = sessionStorage.getItem(storageKey) ?? crypto.randomUUID()
  sessionStorage.setItem(storageKey, key)
  try {
    const data = await request<T>(path, 'POST', body, { ...headers, 'Idempotency-Key': key })
    sessionStorage.removeItem(storageKey)
    return data
  } catch (error) {
    if (error instanceof ApiError && error.status < 500) sessionStorage.removeItem(storageKey)
    throw error
  }
}

export const pathFor = (id: string) => '/sessions/' + encodeURIComponent(id)
export const bytes = (value: number) => new Intl.NumberFormat().format(value) + ' B'
export const title = (value: string) => value.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
