import { lazy, StrictMode, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { motion, useReducedMotion } from 'motion/react'
import { useSession } from './useSession'
import { useBenchmark } from './benchmark'
import { Home } from './Home'
import { Mark, usePageVisible } from './Design'
import { request } from './api'
import './styles.css'

const Playground = lazy(() => import('./Playground').then(({ Playground }) => ({ default: Playground })))
const Studio = lazy(() => import('./Studio').then(({ Studio }) => ({ default: Studio })))
const Research = lazy(() => import('./Research').then(({ Research }) => ({ default: Research })))
const Documentation = lazy(() => import('./Documentation').then(({ Documentation }) => ({ default: Documentation })))

const pages = [
  ['home', 'Home'], ['studio', 'Memory Studio'], ['playground', 'Playground'],
  ['research', 'Research Lab'], ['docs', 'Documentation'],
] as const
type Page = typeof pages[number][0]

function getPage(): Page {
  const hash = window.location.hash.slice(1).split('/')[0]
  return pages.find(([id]) => id === hash)?.[0] ?? 'home'
}

function App() {
  const lab = useSession()
  const benchmark = useBenchmark()
  const [page, setPage] = useState<Page>(getPage)
  const [menu, setMenu] = useState(false)
  const [online, setOnline] = useState<boolean | null>(null)
  const reduced = useReducedMotion()
  const visible = usePageVisible()

  useEffect(() => {
    let active = true
    const probe = () => request<{ status: string }>('/health')
      .then((status) => { if (active) setOnline(status.status === 'ok') })
      .catch(() => { if (active) setOnline(false) })
    void probe()
    const interval = window.setInterval(probe, 20_000)
    return () => { active = false; window.clearInterval(interval) }
  }, [])

  useEffect(() => {
    const change = () => {
      setPage(getPage())
      setMenu(false)
      if (!window.location.hash.startsWith('#docs/')) window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])

  return (
    <>
      <div className="paper-atmosphere" aria-hidden="true" data-still={reduced || !visible}><div /></div>
      <a className="skip-link" href="#content" onClick={(event) => {
        event.preventDefault(); document.getElementById('content')?.focus()
      }}>Skip to content</a>
      <header className="topbar">
        <a className="brand" href="#home"><Mark /><span>Mnemo<span className="brand-tail">Studio</span></span></a>
        <button className="menu-trigger quiet" type="button" aria-expanded={menu} aria-controls="site-nav" onClick={() => setMenu(!menu)}>{menu ? 'Close' : 'Menu'}</button>
        <nav id="site-nav" data-open={menu} aria-label="Main navigation" onKeyDown={(event) => {
          if (event.key === 'Escape') { setMenu(false); document.querySelector<HTMLButtonElement>('.menu-trigger')?.focus() }
        }}>
          {pages.map(([id, label]) => <a key={id} href={'#' + id} onClick={() => setMenu(false)} aria-current={page === id ? 'page' : undefined}>{label}</a>)}
        </nav>
        <div className="connection" role="status"><i className={'dot ' + (online ? 'reactivated' : 'dormant')} />{online === null ? 'Checking engine' : online ? 'Engine online' : 'Engine offline'}</div>
      </header>
      <div className="notices">
        {lab.busy && <p className="notice" role="status"><span className="spinner" aria-hidden="true" />{lab.busy}</p>}
        {lab.notice && <p className="notice" role="status">{lab.notice}</p>}
        {lab.warning && <div className="notice" role="status">{lab.warning}
          {lab.session && <button className="quiet" disabled={Boolean(lab.busy)} onClick={() => void lab.refresh()}>Refresh</button>}
        </div>}
        {lab.error && <div className="notice error" role="alert">{lab.error}
          {lab.canRetryRestore && <button className="quiet" onClick={() => void lab.retryRestore()}>Retry session restore</button>}
        </div>}
      </div>
      <motion.div id="content" tabIndex={-1} key={page} initial={reduced ? false : { opacity: .34, y: 10 }} animate={{ opacity: 1, y: 0 }}
        transition={{ duration: reduced ? 0 : 0.44, ease: [0.22, 0.65, 0.25, 1] }}>
        <Suspense fallback={<p className="page" role="status">Loading workspace…</p>}>
          {page === 'studio' && <Studio lab={lab} />}
          {page === 'playground' && <Playground lab={lab} />}
          {page === 'research' && <Research benchmark={benchmark} />}
          {page === 'docs' && <Documentation />}
        </Suspense>
        {page === 'home' && <Home benchmark={benchmark} />}
      </motion.div>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
