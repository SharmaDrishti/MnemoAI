import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { transformWithEsbuild } from 'vite'

const source = await readFile(new URL('../src/api.ts', import.meta.url), 'utf8')
const compiled = await transformWithEsbuild(source, 'api.ts', { loader: 'ts', format: 'esm', sourcemap: false })
const { ApiError, exchange, keyedPost } = await import('data:text/javascript;base64,' + Buffer.from(compiled.code).toString('base64'))
const json = (value, status = 200, headers) => new Response(JSON.stringify(value), { status, headers })

test('an ambiguous add retry reuses the same key and an acknowledged duplicate clears it', async (t) => {
  const storage = new Map()
  t.mock.method(globalThis, 'fetch', async () => { throw new Error('Network interruption') })
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    getItem: (key) => storage.get(key), setItem: (key, value) => storage.set(key, value),
    removeItem: (key) => storage.delete(key),
  } })
  const path = '/sessions/scope/memories'
  try {
    await assert.rejects(keyedPost(path, { text: 'a note', metadata: { b: 2, a: 1 } }), /could not be reached/)
    const [savedKey] = storage.values()
    assert.ok(savedKey)
    let sent
    t.mock.method(globalThis, 'fetch', async (_path, options) => {
      sent = options.headers['Idempotency-Key']
      return json({ id: 'first', status: 'already_exists' })
    })
    assert.deepEqual(await keyedPost(path, { text: 'a note', metadata: { a: 1, b: 2 } }),
      { id: 'first', status: 'already_exists' })
    assert.equal(sent, savedKey)
    assert.equal(storage.size, 0)
  } finally {
    delete globalThis.sessionStorage
  }
})

test('versioned requests send the expected version and expose conflict codes', async (t) => {
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    assert.equal(options.headers['If-State-Version'], 'scope:1')
    return json({ code: 'stale_state_version', detail: 'The session changed' }, 409)
  })
  await assert.rejects(exchange('/history/undo', 'POST', undefined, { 'If-State-Version': 'scope:1' }),
    (failure) => failure instanceof ApiError && failure.code === 'stale_state_version' && failure.status === 409)
})

test('search receipts and optional refresh failures are handled independently', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url) => url.endsWith('/search')
    ? json({ results: [] }, 200, { 'Search-Receipt': 'latest-search' })
    : json({ detail: 'Timeline unavailable' }, 503))
  const result = await exchange('/sessions/scope/search', 'POST', { query: 'mango' })
  await assert.rejects(exchange('/sessions/scope/events'), /Timeline unavailable/)
  assert.equal(result.headers.get('Search-Receipt'), 'latest-search')
  assert.deepEqual(result.data.results, [])
})
