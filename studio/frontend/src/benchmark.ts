import { useEffect, useState } from 'react'
import { request } from './api'

export const benchmarkPath = '/benchmarks/compact-dormant'

const metricDefinitions = {
  embedding_bytes: ['Stored embedding bytes', 'bytes'],
  total_sqlite_bytes: ['Total SQLite bytes', 'bytes'],
  active_index_bytes: ['Active index bytes', 'bytes'],
  session_retention: ['Evidence-session retention', 'fraction'],
  session_retrieval: ['Evidence-session retrieval', 'fraction'],
  retrieved_turn_partial: ['Marked-turn partial retrieval', 'fraction'],
  dormant_sessions: ['Dormant sessions retained', 'mean'],
  permanent_deletion_events: ['Permanent deletion events', 'count'],
  dormant_evidence: ['Retained dormant evidence sessions', 'count'],
  dormant_evidence_recovered: ['Recovered dormant evidence sessions', 'count'],
  fallback_questions: ['Questions that triggered fallback', 'count'],
  search_seconds: ['Search time excluding query embedding', 'seconds'],
  query_embedding_seconds: ['Query embedding time', 'seconds'],
  query_and_search_seconds: ['Query embedding plus search time', 'seconds'],
  regeneration_seconds: ['Regeneration time', 'seconds'],
  regeneration_count: ['Embeddings regenerated', 'mean'],
} as const

export type Metric = keyof typeof metricDefinitions
type Results = Record<Metric, number> & { histories: number; eligible: number }

export interface Benchmark {
  histories_completed: number
  config: {
    development_indices: string
    model: string
    model_revision: string
    platform: string
    python: string
    active_index_bytes: number
    total_sqlite_bytes: number
    output_bytes: number
    fallback_limit: number
    retention: string
    ingestion_embeddings: string
    prior_confirmed_recalls: number
  }
  results: { noncompact: Results; compact: Results }
}

export const metrics = Object.keys(metricDefinitions) as Metric[]
export const metricLabel = (metric: Metric) => metricDefinitions[metric][0]
const units = { bytes: 'B', fraction: '%', mean: '', count: '', seconds: 'ms' }
export const metricUnit = (metric: Metric) => units[metricDefinitions[metric][1]]

export function chartValue(metric: Metric, value: number) {
  if (metricDefinitions[metric][1] === 'seconds') return value * 1000
  if (metricDefinitions[metric][1] === 'fraction') return value * 100
  return value
}

export function formatMetric(metric: Metric, value: number) {
  const kind = metricDefinitions[metric][1]
  const decimals = kind === 'mean' ? 2 : kind === 'seconds' || kind === 'fraction' ? 1 : 0
  const unit = metricUnit(metric)
  const number = chartValue(metric, value).toLocaleString(undefined, {
    minimumFractionDigits: decimals, maximumFractionDigits: decimals,
  })
  return number + (unit === '%' ? '%' : unit ? ' ' + unit : '')
}

export function useBenchmark() {
  const [data, setData] = useState<Benchmark | null>(null)
  const [error, setError] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    let current = true
    setError('')
    request<Benchmark>(benchmarkPath).then((report) => {
      if (!Number.isFinite(report.histories_completed) || !report.config ||
        ![report.results?.compact, report.results?.noncompact].every(
          (row) => row && Number.isFinite(row.eligible) && metrics.every((metric) => Number.isFinite(row[metric])),
        )) throw new Error('The API returned an incomplete benchmark report.')
      if (current) setData(report)
    }).catch((failure: unknown) => {
      if (current) setError(failure instanceof Error ? failure.message : 'Unable to load the benchmark report.')
    })
    return () => { current = false }
  }, [attempt])
  return { data, error, retry: () => retry((count) => count + 1) }
}

export type BenchmarkState = ReturnType<typeof useBenchmark>
