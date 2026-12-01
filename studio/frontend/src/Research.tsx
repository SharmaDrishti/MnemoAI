import { useRef, useState } from 'react'
import { motion, useInView, useReducedMotion } from 'motion/react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { bytes } from './api'
import { benchmarkPath, chartValue, formatMetric, metricLabel, metrics, metricUnit } from './benchmark'
import type { Benchmark, BenchmarkState, Metric } from './benchmark'
import engineering from '../../../reports/product_search_profile.json'
import { AnimatedNumber, Reveal, TextLines, TextReveal } from './Design'

const groups: { label: string; metrics: Metric[] }[] = [
  { label: 'Storage', metrics: ['embedding_bytes', 'total_sqlite_bytes', 'active_index_bytes'] },
  { label: 'Evidence', metrics: ['session_retention', 'session_retrieval', 'retrieved_turn_partial', 'dormant_evidence', 'dormant_evidence_recovered'] },
  { label: 'Lifecycle', metrics: ['dormant_sessions', 'permanent_deletion_events', 'fallback_questions'] },
  { label: 'Latency', metrics: ['search_seconds', 'query_embedding_seconds', 'query_and_search_seconds', 'regeneration_seconds', 'regeneration_count'] },
]

function ComparisonStrip({ metric, benchmark, onSelect }: { metric: Metric; benchmark: Benchmark; onSelect: () => void }) {
  const reduced = useReducedMotion()
  const { noncompact, compact } = benchmark.results
  const maximum = metricUnit(metric) === '%' ? 100 : Math.max(1, chartValue(metric, noncompact[metric]), chartValue(metric, compact[metric]))
  return <button type="button" className="comparison-strip" onClick={onSelect} aria-label={metricLabel(metric) + ', view chart'}>
    <strong>{metricLabel(metric)}</strong>
    <span className="strip-pair">{(['noncompact', 'compact'] as const).map((mode, index) =>
      <span key={mode} data-mode={mode}>
        <span>{mode === 'compact' ? 'Compact' : 'Noncompact'}</span>
        <span className="strip-track" aria-hidden="true">
          <motion.i initial={reduced ? false : { scaleX: 0 }} whileInView={{ scaleX: chartValue(metric, benchmark.results[mode][metric]) / maximum }}
            viewport={{ once: true }} transition={{ duration: reduced ? 0 : .78, delay: reduced ? 0 : index * .09, ease: [0.22, 0.65, 0.25, 1] }} />
        </span>
        <span>{formatMetric(metric, benchmark.results[mode][metric])}</span>
      </span>)}</span>
  </button>
}

export function Research({ benchmark }: { benchmark: BenchmarkState }) {
  const chart = useRef<HTMLDivElement>(null)
  const chartSeen = useInView(chart, { once: true, amount: .2 })
  const [metric, selectMetric] = useState<Metric>('embedding_bytes')
  const reducedMotion = useReducedMotion()
  const report = benchmark.data
  const values = report ? [
    { configuration: 'Noncompact', value: chartValue(metric, report.results.noncompact[metric]), formatted: formatMetric(metric, report.results.noncompact[metric]) },
    { configuration: 'Compact', value: chartValue(metric, report.results.compact[metric]), formatted: formatMetric(metric, report.results.compact[metric]) },
  ] : []
  const unit = metricUnit(metric)
  const group = groups.find((entry) => entry.metrics.includes(metric)) ?? groups[0]

  const questions: { label: string; metric: Metric; finding: string }[] = report ? [
    { label: 'Did compact storage preserve more information?', metric: 'session_retention', finding:
      'Evidence-session retention rose from ' + formatMetric('session_retention', report.results.noncompact.session_retention) + ' to ' + formatMetric('session_retention', report.results.compact.session_retention) + '.' },
    { label: 'How did evidence retrieval change?', metric: 'session_retrieval', finding:
      'Evidence-session retrieval stayed at ' + formatMetric('session_retrieval', report.results.compact.session_retrieval) + ', and marked-turn coverage fell.' },
    { label: 'How did regeneration affect search?', metric: 'search_seconds', finding:
      'Mean search took longer and total SQLite storage rose slightly.' },
  ] : []

  const tradeoffs: Partial<Record<Metric, string>> = report ? {
    session_retrieval: `Evidence-session retrieval remained at ${formatMetric('session_retrieval', report.results.compact.session_retrieval)} in both configurations.`,
    retrieved_turn_partial: `Marked-turn coverage decreased from ${formatMetric('retrieved_turn_partial', report.results.noncompact.retrieved_turn_partial)} to ${formatMetric('retrieved_turn_partial', report.results.compact.retrieved_turn_partial)}.`,
    search_seconds: `Mean search latency increased from ${formatMetric('search_seconds', report.results.noncompact.search_seconds)} to ${formatMetric('search_seconds', report.results.compact.search_seconds)}, excluding query embedding.`,
    total_sqlite_bytes: `Mean total SQLite storage increased slightly, from ${formatMetric('total_sqlite_bytes', report.results.noncompact.total_sqlite_bytes)} to ${formatMetric('total_sqlite_bytes', report.results.compact.total_sqlite_bytes)}.`,
    dormant_evidence_recovered: `Both configurations recovered ${report.results.compact.dormant_evidence_recovered} dormant evidence sessions.`,
  } : {}
  const reduction = (key: 'embedding_bytes' | 'permanent_deletion_events') =>
    report ? (100 * (1 - report.results.compact[key] / report.results.noncompact[key])).toFixed(1) + '%' : ''
  const moreDormant = report ? Math.round(100 * (report.results.compact.dormant_sessions / report.results.noncompact.dormant_sessions - 1)) + '%' : ''

  function showComparison(next: Metric) {
    selectMetric(next)
    const heading = document.getElementById('comparison')
    heading?.focus({ preventScroll: true })
    heading?.scrollIntoView({ behavior: reducedMotion ? 'instant' : 'smooth', block: 'start' })
  }

  return <main className="page reference-page">
    <header className="page-heading research-heading">
      <div><p className="eyebrow">MnemoBench · Research Lab</p><h1><TextLines lines={['Memory efficiency through', <em>intelligent storage</em>]} /></h1>
        <TextReveal>Recoverable memory tiering for resource-constrained AI agents.</TextReveal></div>
      <a className="button quiet" href={'/api/v1' + benchmarkPath} target="_blank" rel="noreferrer">Open raw report</a>
    </header>
    {benchmark.error && <div className="notice error" role="alert">{benchmark.error}
      <button className="quiet" onClick={benchmark.retry}>Retry report</button></div>}
    {!report && !benchmark.error && <p className="muted" role="status">Loading the saved benchmark…</p>}
    {report && <>
      <Reveal className="study-lead report-abstract">
        <div className="report-narrative">
          <p>MnemoAI’s compact memory architecture reduced stored embedding bytes by {reduction('embedding_bytes')}, decreased permanent deletion events by {reduction('permanent_deletion_events')}, and preserved approximately {moreDormant} more dormant sessions within identical storage budgets.</p>
          <p>Evidence-session retention improved from {formatMetric('session_retention', report.results.noncompact.session_retention)} to {formatMetric('session_retention', report.results.compact.session_retention)}, while evidence-session retrieval remained consistent at {formatMetric('session_retrieval', report.results.compact.session_retrieval)}.</p>
          <p>These preliminary findings illustrate the potential of recoverable memory tiering to preserve more information under resource constraints. On-demand embedding regeneration introduces a tradeoff between information preservation and retrieval speed.</p>
        </div>
        <div className="home-results">
          <div><strong><AnimatedNumber value={100 * (1 - report.results.compact.embedding_bytes / report.results.noncompact.embedding_bytes)} suffix="%" /></strong><span>Fewer embedding bytes</span></div>
          <div><strong><AnimatedNumber value={report.results.compact.session_retention * 100} suffix="%" /></strong><span>Evidence-session retention, up from {formatMetric('session_retention', report.results.noncompact.session_retention)}</span></div>
          <div><strong><AnimatedNumber value={report.results.compact.session_retrieval * 100} suffix="%" /></strong><span>Evidence-session retrieval held steady</span></div>
        </div>
      </Reveal>
      <Reveal className="reference-section prose-section evaluation-summary">
        <h2>Evaluation methodology</h2>
        <p>The evaluation compared compact and noncompact MnemoAI configurations across {report.histories_completed} development histories using identical storage constraints and a local CPU-based embedding model.</p>
        <p>Explore the detailed benchmark results to understand the experimental conditions, storage measurements and retrieval tradeoffs.</p>
        <button className="button quiet" type="button" onClick={() => {
          const details = document.getElementById('detailed-results')
          if (details instanceof HTMLDetailsElement) {
            details.open = true
            details.querySelector('summary')?.focus()
          }
        }}>Explore detailed results</button>
      </Reveal>
      <Reveal className="research-ledger">
        <div><h2>Storage and preservation</h2>
          <ComparisonStrip metric="embedding_bytes" benchmark={report} onSelect={() => showComparison('embedding_bytes')} />
          <ComparisonStrip metric="session_retention" benchmark={report} onSelect={() => showComparison('session_retention')} />
          <ComparisonStrip metric="permanent_deletion_events" benchmark={report} onSelect={() => showComparison('permanent_deletion_events')} />
        </div>
        <div><h2>Retrieval and storage tradeoffs</h2>
          <ComparisonStrip metric="search_seconds" benchmark={report} onSelect={() => showComparison('search_seconds')} />
          <ComparisonStrip metric="total_sqlite_bytes" benchmark={report} onSelect={() => showComparison('total_sqlite_bytes')} />
          <ComparisonStrip metric="retrieved_turn_partial" benchmark={report} onSelect={() => showComparison('retrieved_turn_partial')} />
        </div>
      </Reveal>
      <Reveal className="report-questions">
        {questions.map((question) => <div key={question.metric}>
          <h2>{question.label}</h2><p>{question.finding}</p>
          <button type="button" className="quiet" onClick={() => showComparison(question.metric)}>View comparison</button>
        </div>)}
      </Reveal>
      <section className="reference-section report-figure" aria-labelledby="comparison">
        <h2 id="comparison" tabIndex={-1}>Compare configurations</h2>
        <div className="comparison-controls">
          <div className="console-tabs" role="group" aria-label="Measurement category">{groups.map((entry) =>
            <button key={entry.label} aria-pressed={group === entry} onClick={() => selectMetric(entry.metrics[0])}>{entry.label}</button>)}</div>
          <div className="metric-list" role="group" aria-label="Chart measurement">{group.metrics.map((entry) =>
            <button key={entry} className="quiet" aria-pressed={metric === entry} onClick={() => selectMetric(entry)}>{metricLabel(entry)}</button>)}</div>
        </div>
        <motion.div className="chart-heading" key={metric} initial={reducedMotion ? false : { opacity: .45, y: 3 }} animate={{ opacity: 1, y: 0 }}><h3>{metricLabel(metric)}</h3>
          <p className="muted">{values.map((row) => row.configuration + ' ' + row.formatted).join(' · ')}</p></motion.div>
        <div className="benchmark-chart" ref={chart}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart key={chartSeen ? "visible" : "waiting"} data={values} layout="vertical" margin={{ top: 12, right: 20, bottom: 6, left: 0 }}>
              <CartesianGrid horizontal={false} stroke="#d7d5cb" strokeDasharray="3 5" />
              <YAxis type="category" dataKey="configuration" width={108} stroke="#575951" tickLine={false} axisLine={false} />
              <XAxis type="number" stroke="#575951" tickLine={false} domain={unit === '%' ? [0, 100] : [0, 'auto']}
                tickFormatter={(value: number) => value.toLocaleString(undefined, { notation: unit === 'B' ? 'compact' : 'standard' }) + (unit === '%' ? '%' : unit ? ' ' + unit : '')} />
              <Tooltip cursor={{ fill: '#c6cabe43' }} contentStyle={{ background: '#fbfaf5', border: '1px solid #c8c8bb' }}
                labelStyle={{ color: '#232723' }} itemStyle={{ color: '#315562' }}
                formatter={(_value, _name, item) => [item.payload?.formatted ?? '', metricLabel(metric)]} />
              <Bar key={metric} dataKey="value" maxBarSize={35} radius={[0, 3, 3, 0]} isAnimationActive={!reducedMotion && chartSeen} animationDuration={690}>
                <Cell fill="#244e7b" /><Cell fill={['search_seconds', 'total_sqlite_bytes', 'retrieved_turn_partial'].includes(metric) ? '#8d4650' : '#16695b'} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        {tradeoffs[metric] && <p className="chart-tradeoff">{tradeoffs[metric]}</p>}
      </section>
      <details className="reference-section report-details" id="detailed-results">
        <summary>Detailed Results &amp; Methodology</summary>
        <details className="data-table"><summary>All measured values</summary><div className="table-scroll">
          <table className="reference-table">
            <caption>Stored report values. Sizes, latencies, dormant counts and regenerations are means where applicable. Event counts and evidence counts are totals.</caption>
            <thead><tr><th scope="col">Measurement</th><th scope="col">Noncompact</th><th scope="col">Compact</th></tr></thead>
            <tbody>{metrics.map((key) => <tr key={key}><th scope="row">{metricLabel(key)}</th>
              <td>{formatMetric(key, report.results.noncompact[key])}</td><td>{formatMetric(key, report.results.compact[key])}</td></tr>)}</tbody>
          </table>
        </div></details>
        <section className="reference-section report-config">
        <h2>Experiment configuration</h2>
        <dl className="reference-details">
          <div><dt>Completed paired histories</dt><dd>{report.histories_completed}</dd></div>
          <div><dt>Evidence-eligible histories</dt><dd>{report.results.compact.eligible}</dd></div>
          <div><dt>Development slice</dt><dd>{report.config.development_indices} (end exclusive)</dd></div>
          <div><dt>Policy</dt><dd>{report.config.retention.toUpperCase()}</dd></div>
          <div><dt>Active index cap</dt><dd>{bytes(report.config.active_index_bytes)}</dd></div>
          <div><dt>Total SQLite cap</dt><dd>{bytes(report.config.total_sqlite_bytes)}</dd></div>
          <div><dt>Output cap</dt><dd>{bytes(report.config.output_bytes)}</dd></div>
          <div><dt>Dormant candidate limit</dt><dd>{report.config.fallback_limit}</dd></div>
          <div><dt>Prior confirmed recalls</dt><dd>{report.config.prior_confirmed_recalls}</dd></div>
          <div><dt>Model</dt><dd>{report.config.model}</dd></div>
          <div><dt>Model revision</dt><dd><code>{report.config.model_revision}</code></dd></div>
          <div><dt>Ingestion embeddings</dt><dd>{report.config.ingestion_embeddings}</dd></div>
          <div><dt>Environment</dt><dd>{report.config.platform}, Python {report.config.python}</dd></div>
        </dl>
        </section>
        <section className="reference-section prose-section">
      <h2>Methodology and limitations</h2>
      <p>Each history ran under both configurations with the same budgets, source representation, candidate limit, and pinned model. Ingestion reused cached vectors. Query embeddings and any dormant reranking ran locally. Evidence labels and answers were used only for scoring after retrieval.</p>
      <ul>
        <li><strong>Embedding storage</strong> measures bytes used by stored vectors. <strong>Total database storage</strong> includes text, vectors, indexes, metadata and SQLite overhead.</li>
        <li><strong>Retrieval latency</strong> is the time spent finding and ranking source text. The main chart excludes query embedding, which is measured separately.</li>
        <li><strong>Evidence retention</strong> measures how much labeled evidence remained in stored sessions.</li>
        <li><strong>Evidence retrieval</strong> measures how much labeled evidence appeared in returned sessions. Marked-turn partial retrieval separately checks coverage of source spans.</li>
        <li><strong>Answer accuracy</strong> measures whether an answer is correct. This study only evaluated retrieval and source coverage.</li>
      </ul>
      <ul aria-label="Measured findings">
        {Object.values(tradeoffs).map((finding) => <li key={finding}>{finding}</li>)}
      </ul>
      <p>The study compared two MnemoAI configurations and provides no basis for ranking MnemoAI against frontier memory systems. This small development sample had been used in earlier analysis and includes an abstention case. Histories can share background sessions. Held-out questions were excluded. Single-run, in-memory CPU timings exclude model loading and disk latency. These results do not establish generalization or a benefit from optional cognitive mechanisms.</p>
        </section>
      </details>
    </>}
    <details className="reference-section report-details">
      <summary>Search latency engineering replay</summary>
      <p>Separate timing run on the same {engineering.histories} reused development histories, with three searches per history. Query encoding was excluded. This small replay is descriptive.</p>
      <div className="table-scroll"><table className="reference-table">
        <caption>Milliseconds across per-history medians. The archived release results above come from a separate run.</caption>
        <thead><tr><th scope="col">Configuration</th><th scope="col">Version</th><th scope="col">Mean</th><th scope="col">Median</th><th scope="col">p95</th></tr></thead>
        <tbody>{(['noncompact', 'compact'] as const).flatMap((mode) => (['original', 'optimized'] as const).map((version) => {
          const result = engineering.runs[version][mode]
          return <tr key={mode + version}><th scope="row">{mode}</th><td>{version}</td>
            <td>{result.mean_ms.toFixed(2)}</td><td>{result.median_ms.toFixed(2)}</td><td>{result.p95_ms.toFixed(2)}</td></tr>
        }))}</tbody>
      </table></div>
      <p>Ranked source windows, storage and regeneration counts matched between versions. Compact regeneration accounted for most of the observed mean latency.</p>
    </details>
  </main>
}
