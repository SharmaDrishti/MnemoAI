# Stage A results: source-linked representation

## Scope and implementation

The fixed hypotheses, five development IDs, two budgets and methodology were written in `stage_a_plan.md` before implementation. No held-out question was evaluated. The five examples were not in earlier direct 50-question studies or the 50:60 granularity comparison, but were included in prior aggregate development EDA and can share sessions; they are not an independent test. One is an abstention question, leaving **four** eligible for evidence metrics. These results cannot establish general superiority or support statistical significance claims.

The separate `stage_a_units.py` represents full sessions, turns, non-overlapping consecutive turn pairs and mechanical sentence-like passages. Each has an opaque unique memory ID, original session ID and occurrence, speaker, timestamp, turn index, original character offsets, exact target text, embedding representation in SQLite, and relation-labeled context spans. User and assistant turns are both retained. Non-session units include up to 160 characters from previous/next turns, and passage units include adjacent sentence-like spans. These are not verified atomic facts. Context is carried in the stored and retrieved payload, is itself embedded, and is charged to the database; a bound cannot guarantee resolution of all references or negation. The `target` and `payload` columns duplicate some text and both copies are included in storage accounting.

`stage_a_store.py` uses the same schema and indexes for all representations, with FIFO or length-priority admission and deletion on overflow. Its budget applies to **the full physical SQLite file image**, `page_count × page_size`, including rows, original/context text, embeddings, source metadata, indexes, free pages and other SQLite overhead. It uses in-memory SQLite and verifies the serialized file size; `VACUUM` is run after overflow eviction. Thus ingestion timings include a deliberately naive in-memory compaction implementation, not physical-disk write latency. Every bounded store and every output context passed its 1 MB/2 MB and 8,000-byte cap checks.

The ranking function receives only active SQLite rows and the query vector; it has no source archive or scratch-cache parameter. The experimental harness nevertheless decodes the benchmark and holds source inputs and precomputed embeddings in process memory for evaluation/preprocessing. These artifacts are **not part of the accessible-store byte cap**. Model weights, raw dataset, Python object overhead and temporary serialization are also excluded. Do not interpret a 1 MB/2 MB store budget as a total-process or end-to-end storage budget. Per-history scratch payload+vector JSON size averaged 77.58 MB (max 79.12 MB), and observed process peak RSS was 2,046,279,680 bytes on this Mac, including source JSON decoding, model and Python. Production experiments would need to account for or remove these preprocessing artifacts. Input/session IDs are provenance only; neither label-bearing IDs nor future questions or gold flags enter embeddings, retention priority or selection.

## Measured results

Four questions contribute to evidence and literal-answer metrics; resource means include all five. Evidence-session retention means at least one stored unit references a labeled session, not that its answer survived. True-marked-turn coverage requires that source offsets of stored/retrieved targets plus their stored context cover every original character of a `has_answer: true` turn. It is not answer correctness, and turn labels are incomplete for some dataset sessions. The strict character calculation treats omitted whitespace between mechanically trimmed sentence spans as missing, even if text meaning survives; it can therefore understate passage preservation. Literal answer coverage is case-folded substring presence in any single retrieved payload; it can miss paraphrases or match unrelated text, and is not answer accuracy.

### FIFO: two physical SQLite budgets

| Unit | DB budget | Evidence-session retention | Full marked-turn coverage retained | Evidence-session retrieval | Full marked-turn coverage retrieved | Literal answer in output |
|---|---:|---:|---:|---:|---:|---:|
| Session | 1 MB | 12.5% | 12.5% | 0% | 0% | 0% |
| Turn | 1 MB | 6.25% | 0% | 6.25% | 0% | 50% |
| Turn pair | 1 MB | 6.25% | 6.25% | 6.25% | 0% | 50% |
| Passage | 1 MB | 0% | 0% | 0% | 0% | 0% |
| Session | 2 MB | 50.0% | 50.0% | 0% | 0% | 50% |
| Turn | 2 MB | 37.5% | 12.5% | 12.5% | 6.25% | 50% |
| Turn pair | 2 MB | 37.5% | 37.5% | 31.25% | 31.25% | 75% |
| Passage | 2 MB | 0% | 0% | 0% | 0% | 25% |

### Length-priority: two physical SQLite budgets

| Unit | DB budget | Evidence-session retention | Full marked-turn coverage retained | Evidence-session retrieval | Full marked-turn coverage retrieved | Literal answer in output |
|---|---:|---:|---:|---:|---:|---:|
| Session | 1 MB | 0% | 0% | 0% | 0% | 25% |
| Turn | 1 MB | 6.25% | 0% | 0% | 0% | 50% |
| Turn pair | 1 MB | 6.25% | 0% | 6.25% | 0% | 25% |
| Passage | 1 MB | 0% | 0% | 0% | 0% | 25% |
| Session | 2 MB | 6.25% | 6.25% | 0% | 0% | 25% |
| Turn | 2 MB | 43.75% | 0% | 25.0% | 0% | 50% |
| Turn pair | 2 MB | 56.25% | 25.0% | 43.75% | 18.75% | 25% |
| Passage | 2 MB | 12.5% | 0% | 0% | 0% | 25% |

Literal matches without a marked evidence turn can occur in other text or contexts, may be coincidental, and do not establish answer correctness. The session/turn evidence denominator includes gold items excluded by the chronology cutoff. All models use the same source of query vectors and max-chunk cosine ranking; query/reference answer and gold labels do not affect memory selection.

### Full-store references, not matched-budget baselines

| Unit | Mean physical SQLite size | Evidence-session retention | Full marked-turn coverage retained | Evidence-session retrieval | Full marked-turn coverage retrieved | Literal answer in output |
|---|---:|---:|---:|---:|---:|---:|
| Session | 5.25 MB | 100% | 100% | 25.0% | 25.0% | 75% |
| Turn | 9.13 MB | 100% | 100% | 81.25% | 62.5% | 75% |
| Turn pair | 6.90 MB | 100% | 100% | 75.0% | 62.5% | 75% |
| Passage | 75.87 MB | 100% | 37.5% | 62.5% | 12.5% | 50% |

The full-store conditions exceed even the 2 MB budget on average, so they are **unconstrained references**. The passage full-store coverage value is partly a strict-character artifact: punctuation/whitespace discarded at sentence boundaries does not appear in its source spans. It is not evidence that 62.5% of meaning was lost. About 6,720 passage units per history, duplicated adjacent context, vectors and metadata caused the much higher footprint. Sentence-like splitting is heuristic and may fragment abbreviations, URLs or code.

The 8,000-byte output limit skips any unit that cannot fit whole. Full-store session retrieval skipped an average 45.6 oversized candidates per history, compared with no skipped passage units; some evidence-containing sessions cannot be returned even when retained. This is a representation/output packing confound, not proof that storing sessions cannot support high-quality retrieval. A future study can index/retrieve charged source-linked chunks within retained sessions.

## Ranking and resource details

At 2 MB with FIFO, session/turn/pair/passage session MRR@5 were 0.000/0.250/0.500/0.000; nDCG@5 0.000/0.159/0.348/0.000. These are session-label rankings, deduplicating returned session IDs; they are not turn or answer accuracy. The four-question sample precludes reliable ranking conclusions. `reports/stage_a_summary.json` includes both metrics and per-condition costs for every condition; ignored `data/results/stage_a_experiment.json` and `.jsonl` contain per-question evidence, retained and retrieved IDs, source provenance, timings and configurations.

At 2 MB FIFO, mean SQLite bytes (session/turn/pair/passage) were 1.93/1.99/1.99/1.99 MB, embedding JSON 1.50/1.54/1.55/1.48 MB, and stored target+payload text 0.36/0.26/0.31/0.12 MB. The remainder includes metadata, SQLite indexes, row/page overhead and free pages; exact aggregate fields are in the JSON summary. Average cached ranking time was 11.1/11.5/11.3/11.2 ms; shared query embedding averaged 9.0 ms. Mean in-memory ingestion time was 0.09/0.86/0.36/16.02 seconds, with passage time dominated by repeated `VACUUM` and many units. These single-run measurements are not a production database benchmark.

One-time shared preprocessing of all four representations averaged 61.95 seconds per history on this Mac and is excluded from per-condition ingestion times. The experiment measured actual resulting SQLite image bytes, not a token approximation, but equal stores do not equalize query compute, preprocessing, model memory or total-process disk usage.

## Stage B/C status and recommendation

The user requested interface design only; see `stage_a_plan.md` for proposed active/dormant/accessibility/reactivation/deletion and total-store accounting operations, and the proposed conventional/adaptive admission comparison. Neither Stage B nor C is implemented.

Recommendation: stop for review before Stage B. This feasibility experiment demonstrates the representation and accounting work, but its four evidence questions, strict whitespace-sensitive span metric, session output-packing confound, very different physical full-store footprints, and benchmark-only scratch space are insufficient to choose a memory representation or justify reversible forgetting. A separately approved follow-up should first repair exact span coverage (including whitespace), compare a charged subunit reader for retained sessions, and use a larger development sample without tuning on held-out data. That is a recommendation, not implementation in this stage.

## Reproduction

Run `HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/stage_a_experiment.py` and then `.venv/bin/python scripts/stage_a_summarize.py`. These commands write to the fixed Stage A output paths, so copy existing results first if preserving a previous run. The report/configuration contains the pinned dataset checksum, model revision, sample IDs and byte budgets; the aggregate summary records code hashes and Python/NumPy versions. The benchmark must run with the cached model available. The ranking function has no source archive argument; scratch vectors and dataset labels in the evaluation process are not a memory store or a deployed system.
