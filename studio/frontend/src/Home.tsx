import { lazy, Suspense, useRef } from 'react'
import { motion, useInView, useReducedMotion, useScroll, useSpring, useTransform } from 'motion/react'
import { AnimatedNumber, Mark, Reveal, StaticField, TextLines, TextReveal, usePageVisible, WordReveal } from './Design'
import { formatMetric } from './benchmark'
import type { BenchmarkState } from './benchmark'
import { quickstart } from './examples'
import { CompactIllustration, LifecycleLesson, StoragePressure } from './MemoryExplainer'

export type PointerPosition = { x: number; y: number }

const HeroField = lazy(() => import('./HeroField'))

export function Home({ benchmark }: { benchmark: BenchmarkState }) {
  const result = benchmark.data?.results
  const hero = useRef<HTMLElement>(null)
  const pinTrack = useRef<HTMLDivElement>(null)
  const visible = useInView(hero)
  const pageVisible = usePageVisible()
  const pointer = useRef<PointerPosition>({ x: 0, y: 0 })
  const reduced = useReducedMotion()
  // This track has exactly the same height as the sticky scene's available travel.
  const { scrollYProgress } = useScroll({ target: pinTrack, offset: ['start start', 'end start'] })
  const progress = useSpring(scrollYProgress, { stiffness: 165, damping: 34, restDelta: .0001 })
  const labelOpacity = useTransform(progress, [0, .45, .7], [1, 1, 0])

  return <main id="main" className="home-page">
    <section className="hero-sequence" ref={hero}>
      <div className="hero-pin-track" ref={pinTrack} aria-hidden="true" />
      <div className="hero" onPointerMove={(event) => {
        if (reduced || event.pointerType === 'touch') return
        const bounds = event.currentTarget.getBoundingClientRect()
        pointer.current.x = (event.clientX - bounds.left) / bounds.width * 2 - 1
        pointer.current.y = (event.clientY - bounds.top) / bounds.height * 2 - 1
      }} onPointerLeave={() => {
        pointer.current.x = 0
        pointer.current.y = 0
      }}>
      <div className="hero-copy">
        <motion.div initial={reduced ? false : { opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : 0.7 }}>
          <p className="eyebrow"><span className="accent-line" />Resource-aware, recoverable memory infrastructure for AI agents</p>
          <h1><WordReveal phrase="Remember more." /><TextLines lines={[<em>Store smarter.</em>]} delay={.17} /></h1>
          <TextReveal delay={.21}>Set storage limits, keep useful source text, and recover dormant memories with local embeddings.</TextReveal>
          <motion.div className="actions" initial={reduced ? false : { opacity: 0, y: 7 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: reduced ? 0 : .45, delay: reduced ? 0 : .24 }}><a className="button primary" href="#studio">Experience the Memory Lab</a><a className="button quiet" href="#docs">Explore the Documentation</a></motion.div>
          <div className="hero-finding-slot">
          {result && <motion.a className="hero-finding" href="#research" initial={reduced ? false : { opacity: .3, y: 6 }} animate={{ opacity: 1, y: 0 }}
            transition={{ duration: reduced ? 0 : .64, delay: reduced ? 0 : .44 }}>
            <strong><AnimatedNumber value={100 * (1 - result.compact.embedding_bytes / result.noncompact.embedding_bytes)} suffix="%" /></strong>
            <span>Fewer stored embedding bytes with compact dormant memory</span>
          </motion.a>}
          </div>
        </motion.div>
      </div>
      <figure className="hero-plate" aria-label="Conceptual memory spheres">
        <motion.span className="plate-title" style={reduced ? undefined : { opacity: labelOpacity }}>Memory in orbit</motion.span>
        <div className="hero-visual" aria-hidden="true">
          <Suspense fallback={<div className="hero-static"><StaticField /></div>}><HeroField moving={visible && pageVisible && !reduced} reduced={Boolean(reduced)} pointer={pointer}
            progress={progress} /></Suspense>
        </div>
        <motion.figcaption style={reduced ? undefined : { opacity: labelOpacity }}>Conceptual 3D study</motion.figcaption>
      </figure>
      </div>
    </section>
    <div className="home-content">
      <Reveal className="editorial split-story">
        <div><p className="eyebrow">Storage pressure</p><h2><TextLines lines={['Every memory takes up room.']} /></h2>
          <TextReveal>Agents accumulate information over time. Saving both the original text and the numbers that make it searchable consumes storage. Deleting a record can make useful information impossible to recover.</TextReveal>
        </div>
        <StoragePressure />
      </Reveal>
      <Reveal className="editorial split-story compaction-story">
        <div><p className="eyebrow">Compact dormant storage</p><h2><TextLines lines={['Keep the information.', 'Release the vector.']} /></h2>
          <TextReveal>Active memories keep embeddings for search. When a memory goes dormant, compact mode can release its vector and keep the original text. If a later query finds that dormant text, MnemoAI can recreate the vector.</TextReveal>
        </div>
        <CompactIllustration />
      </Reveal>
      <LifecycleLesson />
      <Reveal className="editorial evidence-story">
        <div><p className="eyebrow">Paired development results</p><h2><TextLines lines={['Keep more evidence.', <em>Store fewer vectors.</em>]} /></h2></div>
        {result && <><div className="home-results">
          <div><strong><AnimatedNumber value={100 * (1 - result.compact.embedding_bytes / result.noncompact.embedding_bytes)} suffix="%" /></strong><span>Fewer stored embedding bytes</span></div>
          <div><strong><AnimatedNumber value={100 * (1 - result.compact.permanent_deletion_events / result.noncompact.permanent_deletion_events)} suffix="%" /></strong><span>Fewer permanent-deletion events</span></div>
          <div><strong><AnimatedNumber value={100 * (result.compact.dormant_sessions / result.noncompact.dormant_sessions - 1)} suffix="%" /></strong><span>More dormant sessions retained</span></div>
          <div><strong><AnimatedNumber value={result.compact.session_retention * 100} suffix="%" /></strong><span>Evidence-session retention, up from {formatMetric('session_retention', result.noncompact.session_retention)}</span></div>
        </div><TextReveal>Evidence-session retrieval held at {formatMetric('session_retrieval', result.compact.session_retrieval)} across the {benchmark.data?.histories_completed}-history paired development comparison.</TextReveal></>}
        {benchmark.error && <div className="notice error" role="alert">{benchmark.error}<button className="quiet" onClick={benchmark.retry}>Retry report</button></div>}
        {!result && !benchmark.error && <p role="status">Loading the saved benchmark…</p>}
        <a className="button quiet" href="#research">Explore results and methodology</a>
      </Reveal>
      <Reveal className="editorial split-story integration-story">
        <div><p className="eyebrow">Python integration</p><h2>Source-linked recall for your agent.</h2><p>Add a note and retrieve windows your application can trace to the source.</p><a className="button quiet" href="#docs/quickstart">Open the quickstart</a></div>
        <div className="hero-code"><div>Python · MnemoCore</div><pre><code>{quickstart.split('\n').slice(0, 8).join('\n')}</code></pre></div>
      </Reveal>
      <Reveal className="editorial final-invite"><div><p className="eyebrow">Live engine</p><h2>Put a memory under pressure.</h2><p>Add information, change the budget and observe what moves into dormancy.</p></div><a className="button primary" href="#playground">Open Playground</a></Reveal>
    </div>
    <footer className="site-footer"><a className="brand" href="#home"><Mark />MnemoStudio</a>
      <span>MnemoAI · Local Python memory infrastructure</span><a href="#docs/license">MIT license</a></footer>
  </main>
}
