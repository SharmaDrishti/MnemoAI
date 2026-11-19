# 0.1.0 paired compact-storage validation

This is a fixed, paired development check—not a held-out evaluation or answer-accuracy study. The frozen configuration reused development indices 65:78, which had already appeared in earlier Stage A analysis; 13 histories completed, including one abstention, leaving 12 evidence-eligible questions. Histories can share background sessions. No held-out questions were evaluated.

The only intended experimental difference was `compact_dormant=False` versus `True` in the same Stage C FIFO configuration. Both conditions used the pinned local MiniLM model, cached ingestion vectors, 250,000 logical active-index bytes, 1,600,000 physical SQLite bytes, the same source representation and candidate/output budgets, and no prior gold-driven recall events. The script completed in 7.78 seconds on this Mac; its hard wall-time limit is 600 seconds on macOS, with a complete-pair JSONL checkpoint. A missing cached ingestion vector stops the run rather than recomputing it. Query embeddings and compact dormant reranking use the local model. Retrieval sees retained SQLite text and not the benchmark source or ingestion cache.

| Measurement | Dormant vectors retained | Compact dormant |
|---|---:|---:|
| Mean total SQLite bytes | 1,507,958 | 1,549,233 |
| Mean stored embedding bytes | 425,811 | 238,732 |
| Mean dormant sessions | 10.31 | 15.77 |
| Permanent deletion events across 13 histories | 279 | 208 |
| Evidence-session retention | 79.2% | 91.7% |
| Evidence-session retrieval | 79.2% | 79.2% |
| Marked-turn partial retrieval | 74.0% | 72.4% |
| Dormant labeled evidence recovered / dormant evidence retained | 3 / 3 | 3 / 5 |
| Mean search time, excluding query embedding | 11.2 ms | 105.2 ms |
| Mean query embedding time | 12.0 ms | 12.0 ms |

SQLite means include source text, vectors, indexes, metadata and events. Active bytes are a logical count of active vectors and IDs, not total process memory. Compaction reduced mean embedding bytes by approximately **43.9%**, increased mean retained dormant sessions by approximately **53.0%**, and produced **25.4% fewer deletion events** in this sample. Total SQLite size was approximately **2.7% higher** with compaction because more information and its metadata remained. The outcomes do not establish statistical significance or generalization.

All 12 eligible paired questions tied on evidence-session retrieval. Compact retained more evidence on two eligible questions and tied on ten. Three dormant evidence sessions were retrieved in both conditions; the conditional denominators differ because the conditions retained different memories. The full-source, whitespace-insensitive and partial source-span metrics are saved separately. A retained or retrieved session ID does not prove its answer-bearing content survived, and literal reference-answer substring presence is not answer accuracy.

Compact search regenerated 12 candidates across the 13 histories, spending approximately 1.24 seconds total in regeneration. Timing is a single in-memory CPU run with an already cached model; it excludes model loading and physical-disk latency. Per-history results, output spans and configurations are in ignored `data/results/release_validation_pairs.jsonl`; a shareable aggregate is in `reports/release_validation_summary.json`. The checked-in script refuses to overwrite an existing checkpoint: move or copy it before a future rerun.

Source labels and answers were used for scoring only after retention and retrieval. There is no earlier confirmed-use stream, so these results do not evaluate recall reinforcement. The test does not establish that adaptive admission, decay or biological inspiration is superior.
