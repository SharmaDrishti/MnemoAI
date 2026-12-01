import { useState } from 'react'
import { AnimatePresence, motion, useInView, useReducedMotion } from 'motion/react'
import { useRef } from 'react'
import { Reveal, TextLines } from './Design'

export function StoragePressure() {
  const ref = useRef<HTMLDivElement>(null)
  const visible = useInView(ref, { once: true, amount: 0.4 })
  const reduced = useReducedMotion()
  return <figure className="pressure-figure">
    <div className="figure-heading"><span>Memory database</span><span className="eyebrow">Illustration</span></div>
    <div className="capacity" ref={ref} aria-hidden="true">
      {Array.from({ length: 14 }, (_, index) => <motion.i key={index}
        initial={reduced ? false : { opacity: .2, scaleY: .4 }}
        animate={visible || reduced ? { opacity: 1, scaleY: 1 } : undefined}
        transition={{ duration: reduced ? 0 : .45, delay: reduced ? 0 : index * .065 }} />)}
    </div>
    <figcaption>Source text and embeddings both take up room as an agent remembers more.</figcaption>
  </figure>
}

export function CompactIllustration() {
  const [compact, setCompact] = useState(false)
  const reduced = useReducedMotion()
  return <div className="compaction-figure" data-compact={compact}>
    <div className="figure-heading"><span>A dormant memory</span><span className="eyebrow">Illustration</span></div>
    <div className="segmented" role="group" aria-label="Illustrated storage mode">
      <button aria-pressed={!compact} onClick={() => setCompact(false)}>Noncompact</button>
      <button aria-pressed={compact} onClick={() => setCompact(true)}>Compact</button>
    </div>
    <div className="specimen-map" aria-hidden="true">
      <span className="specimen-spine" />
      <span className="specimen-orb source-orb" />
      <AnimatePresence initial={false}>{!compact && <motion.span className="specimen-orb embedding-orb" initial={{ opacity: 0, scale: reduced ? 1 : .5 }}
        animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: reduced ? 1 : .5 }} transition={{ duration: reduced ? 0 : .36 }} />}</AnimatePresence>
    </div>
    <div className="source-specimen">
      <span className="eyebrow">Original information</span>
      <q>My favorite drink is mango tea.</q>
      <span className="retained-mark">Retained</span>
    </div>
    <div className="vector-specimen">
      <div><span className="eyebrow">Embedding</span><p>A set of numbers used to compare meaning.</p></div>
      <div className="vector-track" aria-hidden="true">
        <AnimatePresence initial={false}>
          {!compact && <motion.div className="vector-bars" initial={reduced ? false : { opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: reduced ? 0 : 9 }} transition={{ duration: reduced ? 0 : .3 }}>
            {[35, 70, 50, 93, 62, 78, 39, 62, 52, 87, 65, 42].map((n, i) => <i key={i} style={{ height: n + '%' }} />)}
          </motion.div>}
        </AnimatePresence>
      </div>
      <p role="status" className="specimen-status">{compact ? 'Dormant vector released · Source text retained' : 'Dormant vector and source text retained'}</p>
    </div>
  </div>
}

const lifecycle = [
  ['Store information', 'Save the original note so the agent can show where a result came from.', 'SQLite stores the source, metadata and source offsets.'],
  ['Generate an embedding', 'The local encoder turns the note into a list of numbers used to compare meaning.', 'The current encoder creates a dense vector from the text.'],
  ['Manage active memory', 'The note and its embedding join the active search pool.', 'The active byte budget limits the amount of indexed vectors in this tier.'],
  ['Demote under pressure', 'The storage policy can move the note into dormancy when active space runs low.', 'The original text can remain in SQLite within the total storage limit.'],
  ['Compact if enabled', 'Compact mode releases the dormant vector and keeps the original note.', 'A noncompact store keeps the vector in this step.'],
  ['Recover the source', 'A dormant lookup can find the note again. If its vector was released, the encoder rebuilds it from the retained text.', 'The fallback is conditional. It can miss relevant dormant sources.'],
  ['Reactivate after use', 'When the application confirms the result helped, the engine can move it back to active memory if space allows.', 'Only a retained result from the current search can be confirmed.'],
]

export function LifecycleLesson() {
  const [step, setStep] = useState(0)
  const [compact, setCompact] = useState(true)
  const reduced = useReducedMotion()
  const dormant = step >= 3 && step <= 5
  const vector = step > 0 && (step !== 4 || !compact)
  const [heading, plain, technical] = lifecycle[step]
  const vectorLabel = step === 0 ? 'Waiting for the encoder'
    : step === 4 && compact ? 'Released · Original text retained'
    : step === 5 && compact ? 'Regenerated from the source' : 'Vector available'
  return <Reveal className="editorial lifecycle-story">
    <p className="eyebrow">Memory lifecycle · Illustration</p><h2><TextLines lines={['How MnemoAI Works']} /></h2>
    <div className="lifecycle-lesson">
      <ol className="lifecycle-selector" aria-label="Lifecycle stages">
        {lifecycle.map(([name], index) => <li key={name}><button onClick={() => setStep(index)}
          aria-current={step === index ? 'step' : undefined} aria-controls="lifecycle-explanation">
          <span>{String(index + 1).padStart(2, '0')}</span>{name}
        </button></li>)}
      </ol>
      <div id="lifecycle-explanation" className="lifecycle-explanation">
        <label><input type="checkbox" checked={compact} onChange={(event) => setCompact(event.target.checked)} /> Illustrate compact storage</label>
        <div className="lifecycle-route" role="group" aria-label="Illustrated memory tier">
          <span aria-current={!dormant ? 'step' : undefined}>Active memory</span>
          <span aria-current={dormant ? 'step' : undefined}>Dormant memory</span>
          <motion.i aria-hidden="true" initial={false} animate={{ x: dormant ? '100%' : '0%' }}
            transition={{ duration: reduced ? 0 : .48, ease: 'easeInOut' }} />
        </div>
        <div className="lifecycle-object" data-tier={dormant ? 'dormant' : 'active'}>
          <div className="lifecycle-tier"><span>{dormant ? 'Dormant storage' : 'Active storage'}</span>
            <span>Illustrative example</span></div>
          <div className="lifecycle-note">
            <span className="eyebrow">Original source text</span>
            <q>My favorite drink is mango tea.</q>
          </div>
          <div className="lifecycle-embedding">
            <span className="eyebrow">Search embedding</span>
            <AnimatePresence initial={false}>
              {vector && <motion.div key="vector" className="vector-bars" aria-hidden="true"
                initial={reduced ? false : { scaleX: 0, opacity: 0 }} animate={{ scaleX: 1, opacity: 1 }}
                exit={{ scaleX: reduced ? 1 : .18, opacity: 0 }} transition={{ duration: reduced ? 0 : .4 }}>
                {[34, 68, 47, 92, 55, 79, 42, 62].map((height, index) => <i key={index} style={{ height: height + '%' }} />)}
              </motion.div>}
            </AnimatePresence>
            <span className="lifecycle-vector-label">{vectorLabel}</span>
          </div>
        </div>
        <motion.div key={step} initial={reduced ? false : { opacity: .5, y: 4 }} animate={{ opacity: 1, y: 0 }}
          transition={{ duration: reduced ? 0 : .3 }} aria-live="polite">
          <h3>{heading}</h3><p>{plain}</p>
          <details><summary>Technical detail</summary><p>{technical}</p></details>
        </motion.div>
        <button className="quiet" disabled={step === lifecycle.length - 1} onClick={() => setStep(step + 1)}>Next stage</button>
      </div>
    </div>
  </Reveal>
}
