import { TextLines, TextReveal } from './Design'
import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { motion, useReducedMotion, useScroll, useSpring } from 'motion/react'
import { agent, configure, install, quickstart, runAgent, snapshots } from './examples'
import license from '../../../LICENSE?raw'

const sections = [
  ['introduction', 'Introduction'], ['installation', 'Installation'], ['quickstart', 'Quickstart'],
  ['lifecycle', 'Architecture and lifecycle'], ['api', 'Python API reference'], ['configuration', 'MnemoCore configuration'],
  ['budgets', 'Storage budgets'], ['policies', 'Admission and archive policies'], ['compact', 'Compact dormant storage'],
  ['recovery', 'Recovery and confirmed use'], ['snapshots', 'Snapshots and restoration'], ['integration', 'Agent integration'],
  ['experimental', 'Experimental mechanisms'], ['limitations', 'Known limitations'], ['license', 'MIT license'],
] as const

function activeSection() {
  const section = window.location.hash.split('/')[1]
  return sections.find(([id]) => id === section)?.[0] ?? 'introduction'
}

function Code({ code, language = 'Python' }: { code: string; language?: string }) {
  const reduced = useReducedMotion()
  const [message, setMessage] = useState('')
  return <div className="code-block" data-copied={message === 'Copied'}>
    <div className="code-toolbar">
      <span className="muted">{language}</span>
      <span role="status" className="muted"><motion.span key={message} initial={reduced ? false : { opacity: .25 }} animate={{ opacity: 1 }}>{message}</motion.span></span>
      <button className="quiet" onClick={async () => {
        try {
          await navigator.clipboard.writeText(code)
          setMessage('Copied')
        } catch {
          setMessage('Clipboard unavailable. Select the text to copy it.')
        }
      }}>Copy {language}</button>
    </div>
    <pre tabIndex={0}><code>{language === 'License' ? code : code.split(/(#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:from|import|with|as|def|if|for|in|return|True|False|None|source)\b|\b\d[\d_]*\b)/).map((part, i) => {
      const kind = part.startsWith('#') ? 'comment' : /^["']/.test(part) ? 'string' : /^\d[\d_]*$/.test(part) ? 'number' : i % 2 ? 'keyword' : ''
      return kind ? <span key={i} className={'syntax-' + kind}>{part}</span> : part
    })}</code></pre>
  </div>
}

function Section({ id, children }: { id: typeof sections[number][0]; children: ReactNode }) {
  return <section className="reference-section prose-section" aria-labelledby={id}>
    <h2 id={id} tabIndex={-1}><TextLines lines={[sections.find(([key]) => key === id)?.[1]]} /></h2>
    {children}
  </section>
}

const methods = [
  ['MnemoCore(…)','Create an in-memory store with byte budgets, policies and optional mechanisms.'],
  ['add(text, metadata=None, *, timestamp=None, importance=None)', 'Store nonempty text with JSON-compatible metadata. Returns a memory ID. An explicit timestamp must include a timezone.'],
  ['search(query, *, limit=5)', 'Return a SearchResponse with source windows, fallback status and reasons, and embedding regeneration count and time in seconds. The window limit is 1–5.'],
  ['confirm_use(memory_id)', 'Confirm a memory returned by the latest search. It must still be retained.'],
  ['inspect(memory_id) / list_memories()', 'Read one or all retained records, including original text, metadata and lifecycle state.'],
  ['stats() / events()', 'Read measured storage statistics and the lifecycle event log.'],
  ['delete(memory_id)', 'Permanently remove a retained memory from the current store.'],
  ['save(path) / MnemoCore.load(path, …)', 'Write or restore a SQLite snapshot, including engine configuration.'],
  ['close() / with MnemoCore(…)', 'Release the in-memory SQLite connection. Context managers close automatically.'],
]

export function Documentation() {
  const [active, setActive] = useState(activeSection)
  const [query, setQuery] = useState('')
  const article = useRef<HTMLElement>(null)
  const reduced = useReducedMotion()
  const { scrollYProgress } = useScroll({ target: article, offset: ['start start', 'end end'] })
  const progress = useSpring(scrollYProgress, { stiffness: 130, damping: 35 })
  const index = useRef(new Map<string, string>())
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const matches = sections.filter(([id, label]) => words.every((word) =>
    (label.toLowerCase() + ' ' + (index.current.get(id) ?? '')).includes(word)))

  useEffect(() => {
    for (const section of article.current?.querySelectorAll('section[aria-labelledby]') ?? []) {
      const id = section.getAttribute('aria-labelledby')
      if (id) index.current.set(id, (section.textContent ?? '').toLowerCase())
    }
    let frame: number
    const navigate = () => {
      if (!window.location.hash.startsWith('#docs')) return
      const section = activeSection()
      setActive(section)
      window.cancelAnimationFrame(frame)
      if (window.location.hash.includes('/')) {
        frame = window.requestAnimationFrame(() => {
          const heading = document.getElementById(section)
          heading?.focus({ preventScroll: true })
          heading?.scrollIntoView({ block: 'start' })
        })
      }
    }
    navigate()
    window.addEventListener('hashchange', navigate)
    return () => {
      window.removeEventListener('hashchange', navigate)
      window.cancelAnimationFrame(frame)
    }
  }, [])

  return <main className="page reference-page documentation-page">
    <div className="docs-layout">
      <aside className="docs-sidebar">
        <div className="doc-scroll-track" aria-hidden="true"><motion.i style={{ scaleX: reduced ? scrollYProgress : progress }} /></div>
        <p className="eyebrow docs-index">MnemoCore reference</p>
        <label className="doc-search">Search documentation
          <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Budgets, snapshots, policies…" />
        </label>
        {words.length > 0 && <p className="doc-count muted" role="status">{matches.length ? matches.length + ' matching sections' : 'No matching sections'}</p>}
        <nav aria-label="Documentation sections">
          {matches.map(([id, name]) => <a key={id} href={'#docs/' + id} aria-current={active === id ? 'location' : undefined}>{name}</a>)}
        </nav>
      </aside>
      <article className="docs-content" ref={article}>
        <header className="page-heading docs-heading"><div><p className="eyebrow">MnemoCore / Developer reference</p><h1><TextLines lines={['Documentation']} /></h1>
          <TextReveal>Install and integrate the local Python memory engine.</TextReveal></div>
          <a className="button quiet" href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">FastAPI reference</a>
        </header>
        <Section id="introduction"><p>MnemoAI is a budget-aware Python memory library for AI agents. MnemoCore stores source text and metadata in SQLite, retrieves relevant source windows with a local embedding model, and exposes memory state and events for inspection.</p><p>Think of active memory as a searchable index on your desk. When it runs out of room, the engine can put the original note in dormant storage. It may be able to find that note later using its words, then rebuild the numbers used for semantic search.</p></Section>
        <Section id="installation">
          <p>Use Python 3.11 or later with SQLite FTS5 and SQLite snapshot support. Install from the local checkout. The first use can download the pinned Sentence Transformer model. Use <code>local_files_only=True</code> once the model is cached if you need offline operation.</p>
          <Code code={install} language="Shell" />
        </Section>
        <Section id="quickstart">
          <p>Add a note with metadata and search for it by meaning. Each result includes text and source spans so the caller can trace its origin.</p>
          <Code code={quickstart} />
        </Section>
        <Section id="lifecycle">
          <div className="documentation-flow" aria-label="Active memory can enter dormancy and be reactivated after confirmed recall">
            <span data-state="active"><i className="dot active" /><b>Active index</b><small>Text and vector</small></span>
            <span data-state="dormant"><i className="dot dormant" /><b>Dormant storage</b><small>Text retained, vector optional</small></span>
            <span data-state="retrieved"><i className="dot retrieved" /><b>Recovered candidate</b><small>Source text reranked for recall</small></span>
          </div>
          <ol>
            <li><strong>Store.</strong> MnemoCore keeps source text, source offsets, state and vector data in SQLite.</li>
            <li><strong>Demote.</strong> When reversible forgetting is enabled, active-budget pressure can move a memory into dormancy.</li>
            <li><strong>Recover.</strong> When fallback triggers, keyword lookup can surface a dormant candidate for reranking.</li>
            <li><strong>Reactivate.</strong> Explicit feedback can return a useful dormant memory to the active set.</li>
            <li><strong>Delete.</strong> The total storage budget can require permanent eviction. Applications can also call <code>delete()</code>.</li>
          </ol>
        </Section>
        <Section id="api">
          <dl className="reference-details api-reference">{methods.map(([method, meaning]) =>
            <div key={method}><dt><code>{method}</code></dt><dd>{meaning}</dd></div>)}</dl>
          <p>See the local FastAPI reference for MnemoStudio’s HTTP contract. Python callers can use MnemoCore directly without starting the server.</p>
        </Section>
        <Section id="configuration">
          <p>Set budgets, admission and archive policies when constructing a store. The Python constructor defaults to FIFO for both policies, with reversible forgetting and recovery enabled. It keeps FP32 vectors by default.</p>
          <Code code={configure} />
          <div className="table-scroll"><table className="reference-table"><caption>Selected constructor defaults</caption>
            <thead><tr><th scope="col">Option</th><th scope="col">Default</th><th scope="col">Purpose</th></tr></thead>
            <tbody>
              <tr><th scope="row"><code>active_bytes</code></th><td>250,000</td><td>Logical active embedding index cap</td></tr>
              <tr><th scope="row"><code>total_bytes</code></th><td>1,600,000</td><td>Physical SQLite image cap</td></tr>
              <tr><th scope="row"><code>admission</code> / <code>archive_policy</code></th><td>FIFO</td><td>Active pressure and total pressure policies</td></tr>
              <tr><th scope="row"><code>reversible</code>, <code>recovery</code></th><td>True</td><td>Demotion and dormant fallback</td></tr>
              <tr><th scope="row"><code>compact_dormant</code></th><td>False</td><td>Optional storage savings with on-demand regeneration</td></tr>
              <tr><th scope="row"><code>decay</code>, <code>reinforcement</code>, <code>associations</code></th><td>False</td><td>Experimental mechanisms</td></tr>
            </tbody>
          </table></div>
          <p>A custom encoder needs <code>embed(text)</code>, optionally <code>embed_chunks(text)</code>, and a stable <code>encoder_id</code>. Use consistent vector dimensions and the same compatible encoder when reopening a snapshot.</p>
        </Section>
        <Section id="budgets">
          <p><code>active_bytes</code> defaults to 250,000 and measures active vector data plus memory IDs. <code>total_bytes</code> defaults to 1,600,000 and covers the complete SQLite image, including dormant text, metadata, indexes and lifecycle events. Both are byte counts. Model weights, temporary tensors and rollback images sit outside these limits.</p>
          <p>Start with at least 512 KiB for workloads like the release short-note fixture and monitor actual use with <code>stats()</code>. If a public operation fails because it cannot fit within its budgets, it can raise <code>BudgetError</code>. The store rolls back the failed operation.</p>
        </Section>
        <Section id="policies">
          <p><code>admission</code> controls active placement under pressure. <code>fifo</code> uses insertion order, <code>lru</code> recency of recorded use, and <code>lfu</code> frequency of recorded use. <code>probation</code> can keep a new memory dormant when the active set is full. <code>adaptive</code> is an experimental score-based policy.</p>
          <p><code>archive_policy=&quot;fifo&quot;</code> chooses older records first when the store must permanently delete data. <code>&quot;strength&quot;</code> uses storage strength. Both prefer dormant candidates for eviction.</p>
        </Section>
        <Section id="compact">
          <p>With <code>compact_dormant=True</code>, dormant records retain text while their vector references are replaced. An embedding no retained record refers to can be removed. Regeneration from retained text adds CPU work when a candidate needs a vector again.</p>
        </Section>
        <Section id="recovery">
          <p><code>recovery=True</code> allows bounded keyword fallback when active search is insufficient. Treat retrieved text as a candidate. Once the application or user confirms that a result helped, call <code>confirm_use()</code> before another search changes the eligible results. Reactivation is subject to the configured budgets. With reinforcement enabled, confirmation can also update strengths.</p>
        </Section>
        <Section id="snapshots">
          <p>Save explicitly to keep changes across application restarts. <code>save()</code> writes an atomic SQLite snapshot and <code>load()</code> restores it. The example uses a temporary directory. Use a path you retain for actual persistence.</p>
          <Code code={snapshots} />
          <p>For a custom encoder, pass the compatible <code>embedder</code> and matching <code>encoder_id</code> to <code>load()</code>. Deleting in the current store does not purge older saved copies.</p>
        </Section>
        <Section id="integration">
          <p>Pass source windows and their provenance to your agent as context. Keep retrieval and confirmed-use feedback separate so reinforcement can reflect observed usefulness.</p>
          <Code code={agent} />
          <p>The repository also includes a runnable local agent demo that stores notes and returns retrieved context.</p>
          <Code code={runAgent} language="Shell" />
        </Section>
        <Section id="experimental">
          <p><code>decay</code>, <code>reinforcement</code> and <code>associations</code> default to false. Adaptive admission is optional. Association updates depend on explicit links available through the lower-level engine. The public MnemoCore facade does not construct links. <code>separate_strength</code> and <code>temporal</code> configure engine behavior. Structured temporal updates require the lower-level API.</p>
        </Section>
        <Section id="limitations">
          <ul>
            <li>Dormant keyword fallback can miss paraphrases or skip dormant candidates when active results appear sufficient.</li>
            <li>Search scores and source coverage do not establish answer correctness.</li>
            <li>MnemoCore instances are not thread-safe. MnemoStudio sessions are in memory and end when the local backend restarts.</li>
            <li>SQL storage limits exclude process memory. Long inputs or regeneration can increase resource use.</li>
            <li>The paired development benchmark evaluates two storage configurations. It does not establish a benefit from experimental reinforcement or generalize to all workloads.</li>
          </ul>
        </Section>
        <Section id="license"><p>MnemoAI is distributed under the MIT license.</p><Code code={license.trim()} language="License" /></Section>
      </article>
    </div>
  </main>
}
