import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { animate, motion, useInView, useReducedMotion } from 'motion/react'

export function usePageVisible() {
  const [visible, setVisible] = useState(() => !document.hidden)
  useEffect(() => {
    const update = () => setVisible(!document.hidden)
    document.addEventListener('visibilitychange', update)
    return () => document.removeEventListener('visibilitychange', update)
  }, [])
  return visible
}

export function Mark() {
  return <svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M4 19C4 10 11 5 19 5c6 0 9 3 9 7 0 7-7 15-15 15-5 0-9-3-9-8Z" stroke="currentColor" strokeWidth="1.35"/>
    <path d="M8 19c0-6 6-10 11-10 3 0 5 2 5 4 0 5-5 10-10 10-4 0-6-1-6-4Z" stroke="currentColor" strokeWidth="1.15"/>
    <path d="M12 18c0-3 4-5 6-5s2 1 2 2c0 3-4 5-6 5-1 0-2-1-2-2Z" fill="#456978"/>
  </svg>
}

export function StaticField() {
  return <div className="static-field" aria-hidden="true"><i /><i /><i /></div>
}

const editorialEase = [0.22, 0.65, 0.25, 1] as const

export function TextLines({ lines, delay = 0 }: { lines: ReactNode[]; delay?: number }) {
  const reduced = useReducedMotion()
  return <>{lines.map((line, index) => <motion.span key={index} className="text-mask"
    initial={reduced ? false : 'waiting'} whileInView="visible" viewport={{ once: true }}>
    <motion.span variants={{
      waiting: { y: '105%', opacity: .3 },
      visible: { y: '0%', opacity: 1, transition: { duration: reduced ? 0 : .78, delay: reduced ? 0 : delay + index * .115, ease: editorialEase } },
    }}>
      {line}
    </motion.span>
  </motion.span>)}</>
}

export function WordReveal({ phrase }: { phrase: string }) {
  const reduced = useReducedMotion()
  return <motion.span className="word-reveal" initial={reduced ? false : 'waiting'} whileInView="visible" viewport={{ once: true }}>
    <span className="sr-only">{phrase}</span>
    <span aria-hidden="true">{phrase.split(' ').map((word, index) =>
      <span className="word-mask" key={index}><motion.span variants={{
        waiting: { y: '105%' },
        visible: { y: '0%', transition: { duration: reduced ? 0 : .72, delay: reduced ? 0 : index * .085, ease: editorialEase } },
      }}>{word}</motion.span></span>
    )}</span>
  </motion.span>
}

export function TextReveal({ children, delay = .11 }: { children: ReactNode; delay?: number }) {
  const reduced = useReducedMotion()
  return <motion.p initial={reduced ? false : { opacity: .38, y: 8 }} whileInView={{ opacity: 1, y: 0 }}
    viewport={{ once: true }} transition={{ duration: reduced ? 0 : .62, delay: reduced ? 0 : delay, ease: editorialEase }}>
    {children}
  </motion.p>
}

export function Reveal({ children, className }: { children: ReactNode; className?: string }) {
  const reduced = useReducedMotion()
  return <motion.section className={className} initial={reduced ? false : { opacity: 0.75, y: 16 }}
    whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.12 }}
    transition={{ duration: reduced ? 0 : 0.72, ease: [0.22, 0.65, 0.25, 1] }}>{children}</motion.section>
}

export function AnimatedNumber({ value, suffix = '', decimals = 1, fromZero = true }: { value: number; suffix?: string; decimals?: number; fromZero?: boolean }) {
  const ref = useRef<HTMLSpanElement>(null)
  const visible = useInView(ref, { once: true })
  const reduced = useReducedMotion()
  const [display, setDisplay] = useState(fromZero ? 0 : value)
  const last = useRef(fromZero ? 0 : value)
  useEffect(() => {
    if (!visible || reduced) return
    const animation = animate(last.current, value, { duration: 0.65, onUpdate: (next) => {
      last.current = next
      setDisplay(next)
    } })
    return () => animation.stop()
  }, [visible, value, reduced])
  return <span ref={ref}><span aria-hidden="true">{(reduced ? value : display).toFixed(decimals)}{suffix}</span>
    <span className="sr-only">{value.toFixed(decimals)}{suffix}</span></span>
}
