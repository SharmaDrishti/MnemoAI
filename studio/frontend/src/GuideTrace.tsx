import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import type { Lab } from './useSession'

const phases = ['Store', 'Embed', 'Pressure', 'Dormant', 'Search', 'Recover', 'Confirm']

export function GuideTrace({ lab }: { lab: Lab }) {
  const reduced = useReducedMotion()
  const step = lab.demo?.step ?? 0
  const target = lab.demo?.target
  const record = lab.session?.memories.find((memory) => memory.id === target)
  const dormant = record?.status === 'dormant'
  const compact = lab.session?.options.compact_dormant
  const pending = Boolean(lab.demo && lab.busy)
  const searching = pending && step === 3
  const recovered = Boolean(target && lab.events.some((event) => event.node_id === target && event.type === 'recovery'))
  const confirmed = Boolean(target && lab.confirmed.includes(target))
  const returned = Boolean(target && lab.result?.results.some(({ id }) => id === target))
  const showVector = Boolean(record && (!dormant || !compact))
  const phase = step === 0 ? pending ? 1 : 0 : step === 1 ? 2 : step === 2 || step === 3 && !searching ? dormant ? 3 : 2 :
    step === 3 ? 4 : step === 4 ? recovered ? 5 : 4 : confirmed ? 6 : 4
  const recordLabel = record ? dormant ? 'Dormant · source retained' : 'Active · source retained' : target ? 'Memory no longer retained' : 'Waiting for the notebook'
  const outcome = confirmed ? 'Use confirmed' : recovered ? 'Recovery recorded' : returned ? 'Source returned' :
    lab.result && target ? 'Notebook was not returned' : null

  return <figure className="lesson-trace" data-phase={phase} data-searching={searching}>
    <ol className="lesson-stages" aria-label="Guided memory lifecycle">
      {phases.map((name, index) => <li key={name} aria-current={index === phase ? 'step' : undefined}>{name}</li>)}
    </ol>
    <div className="lesson-orbit">
      <span className="lesson-track" aria-hidden="true" />
      <AnimatePresence initial={false}>
        {record && <motion.span key="source" className="lesson-source" aria-hidden="true"
          initial={reduced ? false : { x: -65, opacity: 0, scale: .65 }}
          animate={{ x: 0, opacity: 1, scale: dormant ? .85 : 1 }}
          exit={{ opacity: 0, scale: reduced ? 1 : .65 }} transition={{ duration: reduced ? 0 : .48 }} />}
        {showVector && <motion.span key="vector" className="lesson-vector" aria-hidden="true"
          initial={reduced ? false : { opacity: 0, scale: .5 }} animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: reduced ? 1 : .45, x: reduced ? 0 : 22 }}
          transition={{ duration: reduced ? 0 : .4 }}>
          {Array.from({ length: 12 }, (_, index) => <i key={index} />)}
        </motion.span>}
      </AnimatePresence>
      {searching && <span className="lesson-scan" aria-hidden="true" />}
      {!record && <span className="lesson-placeholder" aria-hidden="true" />}
    </div>
    <figcaption><span>{recordLabel}</span><span>{outcome ?? (searching ? 'Searching live memory' : showVector ? 'Embedding stored' : dormant && compact ? 'Dormant embedding released' : '')}</span></figcaption>
  </figure>
}
